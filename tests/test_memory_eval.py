"""纵向多就诊记忆评测：JSON 与 Postgres 两种后端。"""

from __future__ import annotations

from uuid import uuid4

from med_agent.memory import InMemoryMemoryStore
from med_agent.memory_eval import evaluate_memory_cases, load_memory_cases
from med_agent.postgres_memory import PostgresMemoryStore


def test_memory_eval_json_backend():
    report = evaluate_memory_cases(load_memory_cases(), InMemoryMemoryStore())
    summary = report["summary"]
    assert summary["patients"] == 3
    assert summary["visits"] == 6
    assert summary["recall_precision"] == 1.0
    assert summary["recall_recall"] == 1.0
    assert summary["recall_f1"] == 1.0
    assert summary["replayed_additions"] == 0
    assert summary["duplicate_write_rate"] == 0.0
    assert summary["cross_patient_leakage"] == 0
    assert summary["conflicts_evaluated"] is False


def test_memory_eval_postgres_conflicts(postgres_url):
    tenant = f"eval-{uuid4().hex[:12]}"
    store = PostgresMemoryStore(postgres_url, tenant, cache_ttl_seconds=0)
    try:
        report = evaluate_memory_cases(load_memory_cases(), store)
    finally:
        store.close()

    summary = report["summary"]
    assert summary["recall_f1"] == 1.0
    assert summary["conflicts_evaluated"] is True
    assert summary["conflicts_expected"] == 3
    assert summary["conflicts_detected"] == 3
    assert summary["conflict_detection_rate"] == 1.0
    assert summary["doctor_visible_coverage"] == 1.0
    assert summary["conflict_false_positives"] == 0
    assert summary["duplicate_write_rate"] == 0.0
    assert summary["cross_patient_leakage"] == 0
