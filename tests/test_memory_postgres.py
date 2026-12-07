"""Postgres 记忆后端集成测试。

连接来源（按顺序）：
1. ``MEMORY_TEST_DB_URL`` 指向的真实库（需先执行 001_memory.sql）；
2. 本地 ``pgserver`` 嵌入式 PostgreSQL（自动建表）；
3. 都没有时整个模块 skip。

测试连接使用非超级用户 ``med_app``，确保 RLS 真正生效。
"""

from __future__ import annotations

import uuid
from datetime import datetime

import pytest

psycopg = pytest.importorskip("psycopg")

from med_agent.postgres_memory import PostgresMemoryStore


@pytest.fixture()
def memory_stores(postgres_url, postgres_admin_url):
    created: list[tuple[PostgresMemoryStore, str]] = []

    def make(**kwargs) -> PostgresMemoryStore:
        tenant = f"test-{uuid.uuid4().hex}"
        repository = PostgresMemoryStore(postgres_url, tenant, **kwargs)
        created.append((repository, tenant))
        return repository

    yield make

    for repository, _ in created:
        repository.close()
    with psycopg.connect(postgres_admin_url) as conn:
        for _, tenant in created:
            for table in (
                "memory_event",
                "memory_case",
                "memory_conflict",
                "memory_item",
            ):
                conn.execute(f"DELETE FROM {table} WHERE tenant_id = %s", (tenant,))


@pytest.fixture()
def store(memory_stores):
    return memory_stores()


def test_postgres_write_recall_and_scope_isolation(store, sample_extraction):
    result = store.write("patient-a", sample_extraction, "case-1")
    assert result.written is True

    memory = store.recall("patient-a")
    assert "高血压" in memory.diagnoses
    assert "阿司匹林肠溶片" in memory.medications
    assert memory.case_ids == ["case-1"]
    assert store.recall("patient-b").is_empty


def test_postgres_write_is_idempotent(store, sample_extraction):
    assert store.write("patient-a", sample_extraction, "case-1").written is True
    repeat = store.write("patient-a", sample_extraction, "case-1")
    assert repeat.written is False
    assert repeat.additions == {}


def test_postgres_import_legacy(store):
    from med_agent.schemas.memory import PatientMemory

    memory = PatientMemory(
        scope_id="patient-legacy",
        allergies=["青霉素"],
        diagnoses=["高血压"],
        medications=["阿司匹林"],
        updated_at="2026-01-01T10:00:00+08:00",
        case_ids=["case-old"],
    )
    first = store.import_legacy("patient-legacy", memory)
    assert first == {"items": 3, "cases": 1}

    recalled = store.recall("patient-legacy")
    assert recalled.allergies == ["青霉素"]
    assert recalled.diagnoses == ["高血压"]
    assert recalled.medications == ["阿司匹林"]
    assert recalled.case_ids == ["case-old"]
    assert datetime.fromisoformat(recalled.updated_at) == datetime.fromisoformat(
        "2026-01-01T10:00:00+08:00"
    )

    repeat = store.import_legacy("patient-legacy", memory)
    assert repeat == {"items": 0, "cases": 0}


def test_rls_blocks_cross_tenant_reads(memory_stores, sample_extraction):
    tenant_a = memory_stores()
    tenant_b = memory_stores()

    tenant_a.write("patient-a", sample_extraction, "case-1")

    assert tenant_a.recall("patient-a").diagnoses
    assert tenant_b.recall("patient-a").is_empty


def test_rls_requires_tenant_context(postgres_url):
    with psycopg.connect(postgres_url) as conn:
        assert conn.execute("SELECT count(*) FROM memory_item").fetchone()[0] == 0

        with pytest.raises(psycopg.Error) as exc_info:
            conn.execute(
                "INSERT INTO memory_case (tenant_id, patient_scope, case_id) "
                "VALUES ('tenant-x', 'patient-x', 'case-x')"
            )
        assert "row-level security" in str(exc_info.value)


def test_app_role_is_not_superuser(postgres_admin_url):
    with psycopg.connect(postgres_admin_url) as conn:
        row = conn.execute(
            "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = %s",
            ("med_app",),
        ).fetchone()
    assert row == (False, False)


def _with_allergy(sample_extraction):
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.allergies = ["青霉素"]
    return extraction


def _with_allergy_denial(sample_extraction):
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.allergies = []
    extraction.past_history.allergy_notes = "否认药物过敏"
    return extraction


def _with_diagnosis_denial(sample_extraction):
    extraction = sample_extraction.model_copy(deep=True)
    for condition in extraction.past_history.conditions:
        if condition.name == "高血压":
            condition.present = False
    return extraction


def _with_stop_quote(sample_extraction):
    from med_agent.schemas.emr import EvidenceRef

    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.evidence.append(EvidenceRef(quote="已停用阿托伐他汀。"))
    return extraction


def test_allergy_denial_conflict_and_approval(memory_stores, sample_extraction):
    store = memory_stores()
    store.write("patient-a", _with_allergy(sample_extraction), "case-1")

    result = store.write("patient-a", _with_allergy_denial(sample_extraction), "case-2")
    assert len(result.conflicts) == 1
    conflict = result.conflicts[0]
    assert conflict.category == "allergy"
    assert conflict.status == "pending"
    assert "青霉素" in conflict.summary

    # 冲突未裁决前，原有过敏仍然生效。
    assert "青霉素" in store.recall("patient-a").allergies
    assert len(store.list_conflicts("patient-a")) == 1

    resolved = store.resolve_conflict(
        conflict.conflict_id,
        decision="approved",
        actor="doctor:1",
    )
    assert resolved is not None
    assert resolved.status == "approved"
    assert store.recall("patient-a").allergies == []
    assert store.list_conflicts("patient-a") == []


def test_diagnosis_denial_conflict_and_approval(memory_stores, sample_extraction):
    store = memory_stores()
    store.write("patient-a", sample_extraction, "case-1")

    result = store.write(
        "patient-a", _with_diagnosis_denial(sample_extraction), "case-2"
    )
    conflicts = [item for item in result.conflicts if item.category == "diagnosis"]
    assert len(conflicts) == 1
    assert "高血压" in conflicts[0].summary
    assert "高血压" in store.recall("patient-a").diagnoses

    store.resolve_conflict(
        conflicts[0].conflict_id,
        decision="approved",
        actor="doctor:1",
    )
    assert "高血压" not in store.recall("patient-a").diagnoses


def test_medication_stop_conflict_and_approval(memory_stores, sample_extraction):
    store = memory_stores()
    store.write("patient-a", sample_extraction, "case-1")

    result = store.write("patient-a", _with_stop_quote(sample_extraction), "case-2")
    conflicts = [item for item in result.conflicts if item.category == "medication"]
    assert len(conflicts) == 1
    assert "阿托伐他汀" in conflicts[0].summary
    assert "阿托伐他汀" in store.recall("patient-a").medications

    store.resolve_conflict(
        conflicts[0].conflict_id,
        decision="approved",
        actor="doctor:1",
    )
    assert "阿托伐他汀" not in store.recall("patient-a").medications


def test_conflict_rejection_keeps_existing_memory(memory_stores, sample_extraction):
    store = memory_stores()
    store.write("patient-a", _with_allergy(sample_extraction), "case-1")
    result = store.write("patient-a", _with_allergy_denial(sample_extraction), "case-2")
    conflict = result.conflicts[0]

    resolved = store.resolve_conflict(
        conflict.conflict_id,
        decision="rejected",
        actor="doctor:1",
    )
    assert resolved is not None
    assert resolved.status == "rejected"
    assert store.recall("patient-a").allergies == ["青霉素"]
    assert store.list_conflicts("patient-a") == []


def test_conflict_creation_is_idempotent_for_same_case(
    memory_stores, sample_extraction
):
    store = memory_stores()
    store.write("patient-a", _with_allergy(sample_extraction), "case-1")

    first = store.write("patient-a", _with_allergy_denial(sample_extraction), "case-2")
    assert len(first.conflicts) == 1

    repeat = store.write(
        "patient-a", _with_allergy_denial(sample_extraction), "case-2"
    )
    assert repeat.conflicts == []
    assert len(store.list_conflicts("patient-a")) == 1


def test_recall_ranks_by_query_and_keeps_allergies(memory_stores):
    from med_agent.schemas.memory import PatientMemory

    store = memory_stores(recall_max_items=2)
    store.import_legacy(
        "patient-relevance",
        PatientMemory(
            scope_id="patient-relevance",
            allergies=["青霉素", "头孢"],
            diagnoses=["高血压", "糖尿病", "冠心病"],
            medications=["阿司匹林", "二甲双胍"],
            updated_at="2026-01-01T10:00:00+08:00",
        ),
    )

    memory = store.recall("patient-relevance", query="糖尿病患者的血糖控制")

    assert "糖尿病" in memory.diagnoses
    assert len(memory.diagnoses) <= 2
    # 过敏是硬约束，不按相关性截断。
    assert set(memory.allergies) == {"青霉素", "头孢"}


def test_recall_views_keep_full_memory_and_ranked_prompt(memory_stores):
    from med_agent.schemas.memory import PatientMemory

    store = memory_stores(recall_max_items=2)
    store.import_legacy(
        "patient-views",
        PatientMemory(
            scope_id="patient-views",
            allergies=["青霉素", "头孢"],
            diagnoses=["高血压", "糖尿病", "冠心病"],
            medications=["阿司匹林", "二甲双胍"],
            updated_at="2026-01-01T10:00:00+08:00",
        ),
    )

    full, prompt = store.recall_views(
        "patient-views",
        query="糖尿病患者的血糖控制",
    )

    # 全量视图给规则校验，不能丢条目。
    assert set(full.diagnoses) == {"高血压", "糖尿病", "冠心病"}
    assert set(full.medications) == {"阿司匹林", "二甲双胍"}
    assert set(full.allergies) == {"青霉素", "头孢"}
    # prompt 视图按相关性截断，但过敏仍全量。
    assert len(prompt.diagnoses) == 2
    assert "糖尿病" in prompt.diagnoses
    assert set(prompt.allergies) == {"青霉素", "头孢"}

    # 第二次调用命中缓存，两个视图保持一致。
    full_again, prompt_again = store.recall_views(
        "patient-views",
        query="糖尿病患者的血糖控制",
    )
    assert full_again.diagnoses == full.diagnoses
    assert prompt_again.diagnoses == prompt.diagnoses


def test_postgres_stats(memory_stores, sample_extraction):
    store = memory_stores()
    store.write("patient-a", sample_extraction, "case-1")

    stats = store.stats("patient-a")

    assert stats["items"]["diagnosis"]["active"] == 1
    assert stats["items"]["medication"]["active"] == 3
    assert stats["conflicts"] == {}
    assert stats["cases"] == 1
    assert stats["access_log"] >= 1


def test_recall_cache_hit_and_invalidation(memory_stores, sample_extraction):
    from med_agent.schemas.emr import Medication

    store = memory_stores(cache_ttl_seconds=60)
    store.write("patient-a", sample_extraction, "case-1")

    first = store.recall("patient-a")
    second = store.recall("patient-a")

    assert first.diagnoses == second.diagnoses
    stats = store.cache_stats()
    assert stats["enabled"] is True
    assert stats["misses"] == 1
    assert stats["hits"] == 1

    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.medications.append(Medication(name="美托洛尔"))
    store.write("patient-a", extraction, "case-2")

    third = store.recall("patient-a")
    assert "美托洛尔" in third.medications
    stats = store.cache_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 2


def test_recall_cache_can_be_disabled(memory_stores, sample_extraction):
    store = memory_stores(cache_ttl_seconds=0)
    store.write("patient-a", sample_extraction, "case-1")

    store.recall("patient-a")
    store.recall("patient-a")

    stats = store.cache_stats()
    assert stats["enabled"] is False
    assert stats["hits"] == 0
    assert stats["entries"] == 0


def test_dual_write_shadow_read_matches(
    memory_stores, tmp_path, sample_extraction
):
    from med_agent.memory import DualWriteMemoryStore, MemoryStore

    secondary = memory_stores()
    repository = DualWriteMemoryStore(
        MemoryStore(tmp_path / "json"),
        secondary,
        tenant_id=secondary.tenant_id,
    )
    try:
        repository.write("patient-a", sample_extraction, "case-1")

        memory = repository.recall("patient-a")

        assert "高血压" in memory.diagnoses
        stats = repository.shadow_stats.snapshot()
        assert stats["total"] == 1
        assert stats["mismatched"] == 0
    finally:
        repository.close()
