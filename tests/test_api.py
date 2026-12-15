from fastapi.testclient import TestClient

from med_agent.api.main import app
from med_agent.memory import MemoryStore
from med_agent.review import ReviewQueue


def test_index_contains_conflict_panel():
    with TestClient(app) as client:
        html = client.get("/").text
    assert 'data-tab="conflicts"' in html
    assert 'id="conflictList"' in html
    assert "患者记忆冲突" in html
    assert 'id="apiKeyInput"' in html


def test_health_and_samples():
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        payload = health.json()
        assert payload["llm"]["mock"] is True
        assert payload["guidelines"]["chunks"] > 0
        assert payload["memory_backend"] == "json"
        assert payload["memory_shadow"] is None

        dialogue = client.get("/api/samples/dialogue")
        assert dialogue.status_code == 200
        assert "患者：" in dialogue.json()["dialogue"]

        questions = client.get("/api/samples/questions")
        assert questions.status_code == 200
        assert len(questions.json()["questions"]) >= 3


def test_generate_export_and_query(sample_dialogue_text):
    with TestClient(app) as client:
        generated = client.post(
            "/api/emr/generate",
            json={"dialogue": sample_dialogue_text},
        )
        assert generated.status_code == 200
        data = generated.json()
        assert data["validation"]["verdict"] == "pass"
        assert data["validation"]["summary"]["critical"] == 0
        assert data["finalized"] is True
        assert data["human_review_required"] is False
        assert data["term_mappings"]
        assert "## 主诉" in data["record_markdown"]
        assert len(data["extraction"]["past_history"]["medications"]) == 3

        exported = client.post(
            "/api/emr/export",
            json={"record_markdown": data["record_markdown"]},
        )
        assert exported.status_code == 200
        assert exported.content[:2] == b"PK"
        assert "wordprocessingml" in exported.headers["content-type"]

        answer = client.post(
            "/api/guidelines/query",
            json={"query": "一般高血压患者的降压目标是多少？", "top_k": 4},
        )
        assert answer.status_code == 200
        rag = answer.json()
        assert rag["insufficient_evidence"] is False
        assert rag["citations"]


def test_memory_conflict_endpoints(monkeypatch):
    from med_agent.schemas.memory import MemoryConflict

    class ConflictStore:
        def __init__(self):
            self.calls = []

        def list_conflicts(self, patient_id, *, status="pending"):
            return [
                MemoryConflict(
                    conflict_id="conflict-1",
                    category="allergy",
                    created_at="2026-01-01T10:00:00+08:00",
                    summary="既往过敏“青霉素”，本次记录“否认药物过敏”。",
                    status=status,
                )
            ]

        def resolve_conflict(self, conflict_id, *, decision, actor="doctor"):
            self.calls.append((conflict_id, decision, actor))
            return MemoryConflict(
                conflict_id=conflict_id,
                category="allergy",
                created_at="2026-01-01T10:00:00+08:00",
                summary="既往过敏“青霉素”，本次记录“否认药物过敏”。",
                status=decision,
                resolved_by=actor,
                resolved_at="2026-01-01T11:00:00+08:00",
            )

        def stats(self, patient_id=None):
            return {
                "scope_id": patient_id,
                "items": {"allergy": {"active": 1}},
                "conflicts": {},
                "cases": 1,
                "access_log": 2,
            }

    store = ConflictStore()
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: store)

    with TestClient(app) as client:
        listed = client.get(
            "/api/memory/conflicts",
            params={"patient_id": "patient-a"},
        )
        assert listed.status_code == 200
        assert listed.json()["conflicts"][0]["conflict_id"] == "conflict-1"

        resolved = client.post(
            "/api/memory/conflicts/conflict-1/resolve",
            json={"decision": "approved", "actor": "doctor:1"},
        )
        assert resolved.status_code == 200
        assert resolved.json()["conflict"]["status"] == "approved"

        stats = client.get(
            "/api/memory/stats",
            params={"patient_id": "patient-a"},
        )
        assert stats.status_code == 200
        assert stats.json()["stats"]["items"]["allergy"]["active"] == 1

    assert store.calls == [("conflict-1", "approved", "doctor:1")]


def test_guideline_query_with_patient_context(
    monkeypatch, tmp_path, sample_extraction
):
    store = MemoryStore(tmp_path / "memory")
    store.write("P-100", sample_extraction, "case-1")
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: store)

    with TestClient(app) as client:
        response = client.post(
            "/api/guidelines/query",
            json={
                "query": "一般高血压患者的降压目标是多少？",
                "top_k": 4,
                "patient_id": "P-100",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["patient_id"] == "P-100"
        assert "高血压" in data["patient_context"]
        assert data["citations"]


def test_review_queue_api_approve_writes_memory(
    monkeypatch, tmp_path, sample_extraction
):
    queue = ReviewQueue(tmp_path / "queue.json")
    store = MemoryStore(tmp_path / "memory")
    item = queue.enqueue(
        reason="高风险字段",
        record_markdown="# draft",
        extraction=sample_extraction.model_dump(mode="json"),
        diffs=[],
        high_risk_fields=["past_history.medications"],
        patient_scope="P-001",
        case_id="case-1",
    )
    monkeypatch.setattr("med_agent.api.main.get_review_queue", lambda: queue)
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: store)

    with TestClient(app) as client:
        listed = client.get("/api/review/queue")
        assert listed.status_code == 200
        assert listed.json()["pending"] == 1
        assert "guideline_evidence" in listed.json()["items"][0]
        resolved = client.post(
            f"/api/review/{item.item_id}/resolve",
            json={"decision": "approved"},
        )
        assert resolved.status_code == 200
        assert resolved.json()["item"]["status"] == "approved"
        assert resolved.json()["memory_write"]["written"] is True
    assert "高血压" in store.recall("P-001").diagnoses


def test_review_update_then_approve_writes_reviewed_memory(
    monkeypatch, tmp_path, sample_extraction
):
    queue = ReviewQueue(tmp_path / "queue.json")
    store = MemoryStore(tmp_path / "memory")
    item = queue.enqueue(
        reason="高风险字段",
        record_markdown="# 原始草稿",
        extraction=sample_extraction.model_dump(mode="json"),
        diffs=[],
        high_risk_fields=["past_history.conditions"],
        patient_scope="P-EDIT",
        case_id="case-edit",
    )
    monkeypatch.setattr("med_agent.api.main.get_review_queue", lambda: queue)
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: store)

    with TestClient(app) as client:
        patched = client.patch(
            f"/api/review/{item.item_id}",
            json={
                "field_updates": [
                    {
                        "field": "past_history.conditions[0].name",
                        "value": "复核后高血压",
                    }
                ],
                "note": "核对原文后修正诊断名",
            },
        )
        assert patched.status_code == 200
        updated = patched.json()["item"]
        assert (
            updated["extraction"]["past_history"]["conditions"][0]["name"]
            == "复核后高血压"
        )
        assert "复核后高血压" in updated["record_markdown"]
        assert (
            updated["original_extraction"]["past_history"]["conditions"][0]["name"]
            == "高血压"
        )
        assert updated["updated_by"] == "doctor"
        assert updated["audits"][-1]["action"] == "update"

        resolved = client.post(
            f"/api/review/{item.item_id}/resolve",
            json={"decision": "approved", "note": "同意"},
        )
        assert resolved.status_code == 200
        resolved_item = resolved.json()["item"]
        assert resolved_item["status"] == "approved"
        assert [entry["action"] for entry in resolved_item["audits"]] == [
            "update",
            "approve",
        ]

    memory = store.recall("P-EDIT")
    assert "复核后高血压" in memory.diagnoses
    assert "高血压" not in memory.diagnoses


def test_review_resolve_with_field_updates(monkeypatch, tmp_path, sample_extraction):
    queue = ReviewQueue(tmp_path / "queue.json")
    store = MemoryStore(tmp_path / "memory")
    item = queue.enqueue(
        reason="高风险字段",
        record_markdown="# draft",
        extraction=sample_extraction.model_dump(mode="json"),
        diffs=[],
        high_risk_fields=["past_history.medications"],
        patient_scope="P-RESOLVE",
        case_id="case-resolve",
    )
    monkeypatch.setattr("med_agent.api.main.get_review_queue", lambda: queue)
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: store)

    with TestClient(app) as client:
        resolved = client.post(
            f"/api/review/{item.item_id}/resolve",
            json={
                "decision": "approved",
                "field_updates": [
                    {"field": "past_history.medications[0]", "op": "remove"}
                ],
                "note": "删除原文未提及的药物",
            },
        )
        assert resolved.status_code == 200
        resolved_item = resolved.json()["item"]
        assert len(resolved_item["extraction"]["past_history"]["medications"]) == 2
        assert [entry["action"] for entry in resolved_item["audits"]] == [
            "update",
            "approve",
        ]

    memory = store.recall("P-RESOLVE")
    assert "氨氯地平" not in memory.medications
    assert "阿司匹林肠溶片" in memory.medications


def test_review_update_rejects_invalid_field_and_resolved_item(
    monkeypatch, tmp_path, sample_extraction
):
    queue = ReviewQueue(tmp_path / "queue.json")
    item = queue.enqueue(
        reason="高风险字段",
        record_markdown="# draft",
        extraction=sample_extraction.model_dump(mode="json"),
        diffs=[],
        high_risk_fields=[],
        patient_scope=None,
        case_id=None,
    )
    monkeypatch.setattr("med_agent.api.main.get_review_queue", lambda: queue)

    with TestClient(app) as client:
        invalid = client.patch(
            f"/api/review/{item.item_id}",
            json={
                "field_updates": [
                    {"field": "confidence.chief_complaint.text", "value": 0.1}
                ]
            },
        )
        assert invalid.status_code == 422
        assert queue.get(item.item_id).extraction["patient"]["age"] == "58岁"

        assert (
            client.post(
                f"/api/review/{item.item_id}/resolve",
                json={"decision": "rejected"},
            ).status_code
            == 200
        )
        assert (
            client.patch(
                f"/api/review/{item.item_id}",
                json={"record_markdown": "# late edit"},
            ).status_code
            == 409
        )


def test_review_update_markdown_only(monkeypatch, tmp_path, sample_extraction):
    queue = ReviewQueue(tmp_path / "queue.json")
    item = queue.enqueue(
        reason="高风险字段",
        record_markdown="# draft",
        extraction=sample_extraction.model_dump(mode="json"),
        diffs=[],
        high_risk_fields=[],
        patient_scope=None,
        case_id=None,
    )
    monkeypatch.setattr("med_agent.api.main.get_review_queue", lambda: queue)

    with TestClient(app) as client:
        patched = client.patch(
            f"/api/review/{item.item_id}",
            json={"record_markdown": "# 医生修订后的草稿", "note": "补充说明"},
        )
        assert patched.status_code == 200
        updated = patched.json()["item"]
        assert updated["record_markdown"] == "# 医生修订后的草稿"
        assert updated["extraction"] == item.extraction
        assert updated["original_record_markdown"] == "# draft"


def test_validation_errors(sample_dialogue_text):
    with TestClient(app) as client:
        assert client.post("/api/emr/generate", json={"dialogue": ""}).status_code == 422
        assert (
            client.post("/api/guidelines/query", json={"query": ""}).status_code == 422
        )
        assert (
            client.post(
                "/api/emr/export", json={"record_markdown": ""}
            ).status_code
            == 422
        )
