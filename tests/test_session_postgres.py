"""PostgreSQL 会话存储集成测试（使用非超级用户验证 RLS）。"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

import pytest

psycopg = pytest.importorskip("psycopg")

from med_agent.sessions import (
    PostgresSessionStore,
    SessionConflict,
    SessionService,
)


@pytest.fixture()
def session_stores(postgres_url, postgres_admin_url):
    created: list[tuple[PostgresSessionStore, str]] = []

    def make(tenant: str | None = None) -> tuple[PostgresSessionStore, str]:
        tenant_id = tenant or f"test-{uuid.uuid4().hex}"
        store = PostgresSessionStore(postgres_url, tenant_id)
        created.append((store, tenant_id))
        return store, tenant_id

    yield make

    for store, _ in created:
        store.close()
    with psycopg.connect(postgres_admin_url) as conn:
        for _, tenant_id in created:
            for table in ("session_message", "session"):
                conn.execute(
                    f"DELETE FROM {table} WHERE tenant_id = %s", (tenant_id,)
                )


def test_postgres_session_crud_messages_and_rls(session_stores):
    store, tenant = session_stores()
    service = SessionService(
        store,
        __import__("med_agent.config", fromlist=["get_settings"])
        .get_settings()
        .model_copy(
            update={
                "session_tenant_id": tenant,
                "session_ttl_minutes": 30,
                "session_max_lifetime_hours": 24,
            }
        ),
    )
    session = service.create(
        kind="emr", patient_id="P-PG", owner="doctor:alice", title="PG"
    )
    assert service.get(session.session_id).title == "PG"

    msg = service.append_message(
        session.session_id,
        role="doctor",
        content={"type": "dialogue", "dialogue": "内容"},
        state_ref={"k": "v"},
    )
    assert msg.turn_index == 1
    messages = service.list_messages(session.session_id)
    assert messages[0].content["dialogue"] == "内容"
    assert messages[0].state_ref == {"k": "v"}

    updated = service.update(
        session.session_id, expected_version=1, title="PG-2"
    )
    assert updated.version == 2
    with pytest.raises(SessionConflict):
        service.update(session.session_id, expected_version=1, title="stale")

    other, _ = session_stores()
    assert other.get(session.session_id) is None
    assert other.list() == []

    assert service.list(owner="doctor:alice")[0].session_id == session.session_id
    assert service.list(patient_id="P-PG")[0].session_id == session.session_id
    assert service.stats()["messages"] == 1

    assert service.delete(session.session_id) is True
    assert service.get(session.session_id) is None
    assert service.delete(session.session_id) is False


def test_postgres_session_expiry_and_purge(session_stores):
    store, tenant = session_stores()
    from med_agent.config import get_settings

    service = SessionService(
        store,
        get_settings().model_copy(update={"session_tenant_id": tenant}),
    )
    session = service.create(kind="qa", patient_id=None, owner="doctor")
    service.append_message(
        session.session_id,
        role="doctor",
        content={"type": "qa_question", "text": "问题"},
    )
    past = (datetime.now().astimezone() - timedelta(minutes=1)).isoformat(
        timespec="seconds"
    )
    service.update(session.session_id, expected_version=1, expires_at=past)
    assert service.get(session.session_id).status == "expired"
    purged = store.purge_expired(datetime.now().astimezone())
    assert session.session_id in purged
    assert service.list_messages(session.session_id) == []


def test_postgres_checkpointer_resume_across_graph_rebuild(
    postgres_admin_url,
    monkeypatch,
    tmp_path,
    sample_dialogue_text,
    sample_extraction,
):
    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("langgraph.checkpoint.postgres")
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.types import Command
    from psycopg.rows import dict_row

    from med_agent.graph import emr_graph
    from med_agent.memory import MemoryStore
    from med_agent.review import ReviewQueue
    from med_agent.schemas.emr import Medication

    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.medications.append(
        Medication(name="替格瑞洛", dose="90mg", frequency="bid", evidence=[])
    )
    queue = ReviewQueue(tmp_path / "queue.json")
    memory = MemoryStore(tmp_path / "memory")
    monkeypatch.setattr(
        emr_graph, "extract_emr", lambda dialogue, memory_context="": extraction
    )
    monkeypatch.setattr(emr_graph, "get_review_queue", lambda: queue)
    monkeypatch.setattr(emr_graph, "get_memory_store", lambda: memory)
    conn = psycopg.connect(
        postgres_admin_url,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    )
    saver = PostgresSaver(conn)
    saver.setup()
    monkeypatch.setattr(emr_graph, "get_checkpointer", lambda: saver)
    session_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}
    try:
        emr_graph.clear_graph_cache()
        graph = emr_graph.get_emr_graph()
        result = graph.invoke(
            {
                "dialogue_raw": sample_dialogue_text,
                "patient_id": "P-CKPT",
                "case_id": session_id,
            },
            config=config,
        )
        assert result["review_item_id"]
        item = queue.get(result["review_item_id"])
        assert item is not None and item.status == "pending"

        # 模拟进程重启：丢弃内存中的图实例，用持久化 checkpointer 重建
        emr_graph.clear_graph_cache()
        graph = emr_graph.get_emr_graph()
        snapshot = graph.get_state(config)
        assert snapshot.interrupts
        queue.resolve(item.item_id, "approved")
        final = graph.invoke(Command(resume={"decision": "approved"}), config=config)
        assert final["finalized"] is True
        assert memory.recall("P-CKPT").diagnoses
    finally:
        emr_graph.clear_graph_cache()
        with psycopg.connect(postgres_admin_url) as admin:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                admin.execute(
                    f"DELETE FROM {table} WHERE thread_id = %s", (session_id,)
                )
        conn.close()
