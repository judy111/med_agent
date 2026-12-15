from datetime import datetime, timedelta

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from med_agent.api.main import _authorize_session, app
from med_agent.config import get_settings
from med_agent.memory import MemoryStore
from med_agent.review import ReviewQueue
from med_agent.schemas.emr import Medication
from med_agent.security import Principal
from med_agent.sessions import InMemorySessionStore, SessionService


@pytest.fixture()
def isolated(monkeypatch, tmp_path):
    queue = ReviewQueue(tmp_path / "queue.json")
    memory = MemoryStore(tmp_path / "memory")
    service = SessionService(
        InMemorySessionStore(),
        get_settings().model_copy(update={"session_enabled": True}),
    )
    monkeypatch.setattr("med_agent.api.main.get_session_service", lambda: service)
    monkeypatch.setattr("med_agent.api.main.get_review_queue", lambda: queue)
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: memory)
    monkeypatch.setattr("med_agent.graph.emr_graph.get_review_queue", lambda: queue)
    monkeypatch.setattr("med_agent.graph.emr_graph.get_memory_store", lambda: memory)
    return service, queue, memory


@pytest.fixture()
def high_risk_extraction(sample_extraction):
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.medications.append(
        Medication(name="替格瑞洛", dose="90mg", frequency="bid", evidence=[])
    )
    return extraction


def test_generate_creates_session_and_interrupts_for_human_review(
    isolated, monkeypatch, sample_dialogue_text, high_risk_extraction
):
    calls = {"extract": 0}

    def fake_extract(dialogue, memory_context=""):
        calls["extract"] += 1
        return high_risk_extraction

    monkeypatch.setattr("med_agent.graph.emr_graph.extract_emr", fake_extract)

    with TestClient(app) as client:
        generated = client.post(
            "/api/emr/generate",
            json={"dialogue": sample_dialogue_text, "patient_id": "P-SESSION"},
        )
        assert generated.status_code == 200
        data = generated.json()
        assert data["session_id"] == data["thread_id"]
        assert data["session_status"] == "waiting_review"
        assert data["human_review_required"] is True
        assert data["review_item_id"]

        session_id = data["session_id"]
        detail = client.get(f"/api/sessions/{session_id}")
        assert detail.status_code == 200
        payload = detail.json()
        assert payload["session"]["status"] == "waiting_review"
        assert len(payload["messages"]) == 2
        assert payload["state_summary"]["extraction"]["patient"]["age"] == "58岁"
        assert payload["state_summary"]["review_item_id"] == data["review_item_id"]

        listed = client.get("/api/sessions", params={"status": "waiting_review"})
        assert listed.status_code == 200
        assert session_id in [item["session_id"] for item in listed.json()["items"]]

        # 批准前修改字段，恢复流程必须使用审核后的结果且不重跑抽取
        patched = client.patch(
            f"/api/review/{data['review_item_id']}",
            json={
                "field_updates": [
                    {
                        "field": "past_history.conditions[0].name",
                        "value": "复核后高血压",
                    }
                ],
                "note": "核对原文",
            },
        )
        assert patched.status_code == 200

        resolved = client.post(
            f"/api/review/{data['review_item_id']}/resolve",
            json={"decision": "approved", "note": "同意"},
        )
        assert resolved.status_code == 200
        resolved_data = resolved.json()
        assert resolved_data["item"]["status"] == "approved"
        assert resolved_data["session"]["status"] == "completed"
        assert resolved_data["memory_write"]["written"] is True
        assert resolved_data["resume_error"] is None
        assert calls["extract"] == 1

        after = client.get(f"/api/sessions/{session_id}").json()
        assert after["session"]["status"] == "completed"
        assert after["state_summary"]["review_decision"] == "approved"
        assert after["messages"][-1]["content"]["finalized"] is True

        # 重复处理被队列拒绝，记忆不重复写
        repeat = client.post(
            f"/api/review/{data['review_item_id']}/resolve",
            json={"decision": "approved"},
        )
        assert repeat.status_code == 409

    memory = isolated[2].recall("P-SESSION")
    assert "复核后高血压" in memory.diagnoses
    assert "高血压" not in memory.diagnoses
    assert memory.case_ids == [session_id]


def test_review_reject_resumes_to_rejected_without_memory_write(
    isolated, monkeypatch, sample_dialogue_text, high_risk_extraction
):
    _, _, memory = isolated
    monkeypatch.setattr(
        "med_agent.graph.emr_graph.extract_emr",
        lambda dialogue, memory_context="": high_risk_extraction,
    )
    with TestClient(app) as client:
        generated = client.post(
            "/api/emr/generate",
            json={"dialogue": sample_dialogue_text, "patient_id": "P-REJECT"},
        ).json()
        item_id = generated["review_item_id"]
        resolved = client.post(
            f"/api/review/{item_id}/resolve",
            json={"decision": "rejected", "note": "证据不足"},
        )
        assert resolved.status_code == 200
        data = resolved.json()
        assert data["session"]["status"] == "rejected"
        assert data["memory_write"] is None
        detail = client.get(f"/api/sessions/{generated['session_id']}").json()
        assert detail["session"]["status"] == "rejected"
    assert memory.recall("P-REJECT").is_empty


def test_session_crud_ownership_and_optimistic_lock(isolated):
    _, _, _ = isolated
    with TestClient(app) as client:
        created = client.post(
            "/api/sessions",
            json={"kind": "qa", "patient_id": "P-CRUD", "title": "初始标题"},
        )
        assert created.status_code == 200
        session = created.json()["session"]
        session_id = session["session_id"]
        assert session["kind"] == "qa"

        renamed = client.patch(
            f"/api/sessions/{session_id}",
            json={"title": "新标题", "version": session["version"]},
        )
        assert renamed.status_code == 200
        assert renamed.json()["session"]["title"] == "新标题"
        assert renamed.json()["session"]["version"] == session["version"] + 1

        stale = client.patch(
            f"/api/sessions/{session_id}",
            json={"title": "旧版本", "version": session["version"]},
        )
        assert stale.status_code == 409

        deleted = client.delete(f"/api/sessions/{session_id}")
        assert deleted.status_code == 200
        assert client.get(f"/api/sessions/{session_id}").status_code == 404


def test_expired_session_returns_gone(isolated):
    service, _, _ = isolated
    session = service.create(kind="emr", patient_id=None, owner="doctor")
    past = (datetime.now().astimezone() - timedelta(minutes=1)).isoformat(
        timespec="seconds"
    )
    service.update(session.session_id, expected_version=1, expires_at=past)
    with TestClient(app) as client:
        assert client.get(f"/api/sessions/{session.session_id}").status_code == 410


def test_session_authorization_helper(monkeypatch):
    from med_agent.schemas.session import Session

    monkeypatch.setattr("med_agent.api.main.actor_for", lambda principal: principal.actor)

    session = Session(
        session_id="s1",
        kind="emr",
        owner="alice",
        case_id="s1",
        created_at="2026-01-01T00:00:00+08:00",
        updated_at="2026-01-01T00:00:00+08:00",
        expires_at="2026-01-01T01:00:00+08:00",
    )
    _authorize_session(session, Principal(actor="alice", role="doctor"))
    _authorize_session(session, Principal(actor="root", role="admin"))
    with pytest.raises(HTTPException) as exc:
        _authorize_session(session, Principal(actor="bob", role="doctor"))
    assert exc.value.status_code == 403


def test_long_dialogue_fragments_and_generate(isolated, sample_dialogue_text):
    _, _, _ = isolated
    mid = len(sample_dialogue_text) // 2
    with TestClient(app) as client:
        session = client.post(
            "/api/sessions", json={"kind": "emr", "patient_id": "P-FRAG"}
        ).json()["session"]
        session_id = session["session_id"]
        first = client.post(
            f"/api/sessions/{session_id}/dialogue",
            json={"dialogue": sample_dialogue_text[:mid]},
        )
        assert first.status_code == 200
        second = client.post(
            f"/api/sessions/{session_id}/dialogue",
            json={"dialogue": sample_dialogue_text[mid:]},
        )
        assert second.status_code == 200
        assert second.json()["total_chars"] >= len(sample_dialogue_text)

        generated = client.post(f"/api/sessions/{session_id}/generate", json={})
        assert generated.status_code == 200
        data = generated.json()
        assert data["session_id"] == session_id
        assert data["session_status"] == "completed"
        assert data["finalized"] is True

        huge = client.post(
            f"/api/sessions/{session_id}/dialogue",
            json={"dialogue": "x" * 50_001},
        )
        assert huge.status_code == 409 or huge.status_code == 413


def test_session_reextract_with_explicit_fields(
    isolated, monkeypatch, sample_dialogue_text, sample_extraction
):
    _, _, _ = isolated
    updated = sample_extraction.model_copy(deep=True)
    updated.chief_complaint.text = "复核后主诉"
    monkeypatch.setattr(
        "med_agent.graph.emr_graph.extract_targeted",
        lambda section, context, current, issues: updated,
    )
    with TestClient(app) as client:
        generated = client.post(
            "/api/emr/generate",
            json={"dialogue": sample_dialogue_text},
        ).json()
        session_id = generated["session_id"]
        response = client.post(
            f"/api/sessions/{session_id}/reextract",
            json={"fields": ["chief_complaint.text"]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["changed"] is True
        assert data["extraction"]["chief_complaint"]["text"] == "复核后主诉"
        assert data["reextract_fields"] == ["chief_complaint.text"]
        assert "复核后主诉" in data["record_markdown"]


def test_guideline_qa_session_keeps_history(isolated):
    _, _, _ = isolated
    with TestClient(app) as client:
        session = client.post(
            "/api/sessions", json={"kind": "qa", "title": "高血压问答"}
        ).json()["session"]
        session_id = session["session_id"]
        first = client.post(
            "/api/guidelines/query",
            json={
                "query": "一般高血压患者的降压目标是多少？",
                "top_k": 4,
                "session_id": session_id,
            },
        )
        assert first.status_code == 200
        assert first.json()["session_id"] == session_id

        second = client.post(
            "/api/guidelines/query",
            json={
                "query": "那合并糖尿病呢？",
                "top_k": 4,
                "session_id": session_id,
            },
        )
        assert second.status_code == 200
        assert second.json()["session_id"] == session_id

        detail = client.get(f"/api/sessions/{session_id}").json()
        roles = [message["role"] for message in detail["messages"]]
        assert roles == ["doctor", "assistant", "doctor", "assistant"]
        assert detail["messages"][1]["content"]["type"] == "qa_answer"
        assert detail["messages"][3]["state_ref"]["history_chars"] > 0

        # 不带 session_id 仍是单次问答，不创建/返回会话
        single = client.post(
            "/api/guidelines/query",
            json={"query": "一般高血压患者的降压目标是多少？", "top_k": 4},
        )
        assert single.status_code == 200
        assert single.json()["session_id"] is None


def test_index_contains_sessions_panel():
    with TestClient(app) as client:
        html = client.get("/").text
    assert 'data-tab="sessions"' in html
    assert 'id="sessionList"' in html
    assert 'id="sessionDetail"' in html


def test_session_disabled_keeps_stateless_generate(
    monkeypatch, sample_dialogue_text
):
    settings = get_settings().model_copy(update={"session_enabled": False})
    monkeypatch.setattr("med_agent.api.main.get_settings", lambda: settings)

    def forbid_service():
        raise AssertionError("会话关闭时不应访问会话服务")

    monkeypatch.setattr("med_agent.api.main.get_session_service", forbid_service)
    with TestClient(app) as client:
        generated = client.post(
            "/api/emr/generate", json={"dialogue": sample_dialogue_text}
        )
        assert generated.status_code == 200
        data = generated.json()
        assert data["session_id"] == ""
        assert data["session_status"] == ""
        assert data["finalized"] is True
        assert client.get("/api/sessions").json()["items"] == []
        rejected = client.post(
            "/api/emr/generate",
            json={"dialogue": sample_dialogue_text, "session_id": "s1"},
        )
        assert rejected.status_code == 409
