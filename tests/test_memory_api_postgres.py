"""记忆冲突的 API + Postgres 端到端测试。"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

psycopg = pytest.importorskip("psycopg")

from med_agent.api.main import app
from med_agent.postgres_memory import PostgresMemoryStore
from med_agent.schemas.memory import PatientMemory


@pytest.fixture()
def store(postgres_url, postgres_admin_url):
    tenant = f"test-api-{uuid.uuid4().hex}"
    repository = PostgresMemoryStore(postgres_url, tenant)
    yield repository

    repository.close()
    with psycopg.connect(postgres_admin_url) as conn:
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant,))
        for table in (
            "memory_event",
            "memory_case",
            "memory_conflict",
            "memory_item",
        ):
            conn.execute(f"DELETE FROM {table} WHERE tenant_id = %s", (tenant,))


def test_generate_detects_conflict_and_api_resolves_it(
    monkeypatch, store, sample_dialogue_text
):
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: store)
    monkeypatch.setattr("med_agent.graph.emr_graph.get_memory_store", lambda: store)

    store.import_legacy(
        "patient-e2e",
        PatientMemory(
            scope_id="patient-e2e",
            diagnoses=["糖尿病"],
            updated_at="2026-01-01T10:00:00+08:00",
        ),
    )

    with TestClient(app) as client:
        generated = client.post(
            "/api/emr/generate",
            json={
                "dialogue": sample_dialogue_text,
                "patient_id": "patient-e2e",
            },
        )
        assert generated.status_code == 200
        data = generated.json()
        assert data["finalized"] is True
        assert data["human_review_required"] is False

        conflicts = data["memory_write"]["conflicts"]
        assert len(conflicts) == 1
        assert conflicts[0]["category"] == "diagnosis"
        assert "糖尿病" in conflicts[0]["summary"]
        conflict_id = conflicts[0]["conflict_id"]

        listed = client.get(
            "/api/memory/conflicts",
            params={"patient_id": "patient-e2e"},
        )
        assert listed.status_code == 200
        assert len(listed.json()["conflicts"]) == 1

        resolved = client.post(
            f"/api/memory/conflicts/{conflict_id}/resolve",
            json={"decision": "approved", "actor": "doctor:test"},
        )
        assert resolved.status_code == 200
        assert resolved.json()["conflict"]["status"] == "approved"

        after = client.get(
            "/api/memory/conflicts",
            params={"patient_id": "patient-e2e"},
        )
        assert after.json()["conflicts"] == []

    assert "糖尿病" not in store.recall("patient-e2e").diagnoses
