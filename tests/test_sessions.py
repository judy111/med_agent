from datetime import datetime, timedelta

import pytest

from med_agent.config import get_settings
from med_agent.sessions import (
    InMemorySessionStore,
    SessionConflict,
    SessionService,
)


def _service(**overrides) -> SessionService:
    settings = get_settings().model_copy(update=overrides or {})
    return SessionService(InMemorySessionStore(), settings)


def test_session_create_get_list_and_messages():
    service = _service()
    session = service.create(
        kind="emr", patient_id="P-1", owner="doctor:zhang", title="首诊"
    )
    assert session.status == "active"
    assert session.case_id == session.session_id
    assert session.version == 1
    assert session.patient_id == "P-1"

    fetched = service.get(session.session_id)
    assert fetched is not None and fetched.title == "首诊"
    assert [item.session_id for item in service.list(owner="doctor:zhang")] == [
        session.session_id
    ]
    assert service.list(owner="doctor:other") == []

    first = service.append_message(
        session.session_id,
        role="doctor",
        content={"type": "dialogue", "dialogue": "医生：你好"},
    )
    second = service.append_message(
        session.session_id,
        role="assistant",
        content={"type": "emr_result"},
        state_ref={"review_item_id": "r-1"},
    )
    assert first.turn_index == 1
    assert second.turn_index == 2
    messages = service.list_messages(session.session_id)
    assert [item.role for item in messages] == ["doctor", "assistant"]
    assert service.list_messages(session.session_id, limit=1)[0].turn_index == 2


def test_session_update_uses_optimistic_lock():
    service = _service()
    session = service.create(kind="emr", patient_id=None, owner="doctor")
    updated = service.update(
        session.session_id, expected_version=1, title="新标题"
    )
    assert updated.version == 2
    assert updated.title == "新标题"
    with pytest.raises(SessionConflict):
        service.update(session.session_id, expected_version=1, title="冲突")
    with pytest.raises(ValueError):
        service.update(session.session_id, expected_version=2, owner="x")


def test_session_idle_ttl_expires_and_cleanup_purges_messages():
    service = _service(session_ttl_minutes=30, session_max_lifetime_hours=24)
    session = service.create(kind="emr", patient_id="P-ttl", owner="doctor")
    service.append_message(
        session.session_id,
        role="doctor",
        content={"type": "dialogue", "dialogue": "内容"},
    )
    past = (datetime.now().astimezone() - timedelta(minutes=1)).isoformat(
        timespec="seconds"
    )
    service.update(session.session_id, expected_version=1, expires_at=past)

    expired = service.get(session.session_id)
    assert expired is not None and expired.status == "expired"
    assert service.get_by_review_item("missing") is None
    # 过期会话默认不出现在列表中，也不能通过默认查询拿到（返回 expired 状态供 API 映射 410）
    assert service.list(owner="doctor") == []

    purged = service.cleanup_expired()
    assert purged == 1
    assert service.list_messages(session.session_id) == []


def test_waiting_review_extends_to_max_lifetime():
    service = _service(session_ttl_minutes=1, session_max_lifetime_hours=24)
    session = service.create(kind="emr", patient_id="P-w", owner="doctor")
    waiting = service.mark_waiting_review(
        session.session_id, expected_version=1, review_item_id="item-1"
    )
    assert waiting.status == "waiting_review"
    assert waiting.review_item_id == "item-1"
    assert service.get_by_review_item("item-1").session_id == session.session_id
    created = datetime.fromisoformat(session.created_at)
    expires = datetime.fromisoformat(waiting.expires_at)
    assert expires - created >= timedelta(hours=23)


def test_history_context_is_extractive_and_budgeted():
    service = _service(
        session_context_max_turns=2, session_context_max_chars=120
    )
    session = service.create(kind="qa", patient_id=None, owner="doctor")
    for index in range(3):
        service.append_message(
            session.session_id,
            role="doctor",
            content={"type": "qa_question", "text": f"问题{index}" + "长" * 10},
        )
        service.append_message(
            session.session_id,
            role="assistant",
            content={
                "type": "qa_answer",
                "answer": f"回答{index}" + "答" * 10,
            },
        )
    context = service.build_history_context(session.session_id)
    assert "问题0" not in context  # 只保留最近 2 轮
    assert "问题1" in context and "问题2" in context
    assert len(context) <= 120

    short = service.build_history_context(session.session_id, max_chars=5)
    assert len(short) <= 5


def test_delete_is_soft_delete_and_get_hides():
    service = _service()
    session = service.create(kind="qa", patient_id=None, owner="doctor")
    assert service.delete(session.session_id) is True
    assert service.get(session.session_id) is None
    assert service.delete(session.session_id) is False


def test_session_operational_alerts():
    from med_agent.alerts import evaluate_session_alerts
    from med_agent.metrics import SESSION_RESUME_TOTAL

    service = _service(
        session_alert_enabled=True,
        session_waiting_review_alert_threshold=0,
        session_resume_min_samples=1,
        session_resume_error_rate=0.01,
    )
    session = service.create(kind="emr", patient_id="P-alert", owner="doctor")
    service.mark_waiting_review(
        session.session_id, expected_version=1, review_item_id="item-alert"
    )
    SESSION_RESUME_TOTAL.inc({"outcome": "error"})
    alerts = {
        alert.name
        for alert in evaluate_session_alerts(service, service.settings)
    }
    assert alerts == {
        "session_waiting_review_backlog",
        "session_resume_error_rate",
    }
    disabled = service.settings.model_copy(update={"session_alert_enabled": False})
    assert evaluate_session_alerts(service, disabled) == []
