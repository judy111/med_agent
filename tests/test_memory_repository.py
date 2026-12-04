"""记忆存储合同测试：JSON 与内存实现必须行为一致。"""

from __future__ import annotations

import pytest

from med_agent.memory import (
    DualWriteMemoryStore,
    InMemoryMemoryStore,
    MemoryRepository,
    MemoryStore,
)
from med_agent.schemas.emr import Medication


@pytest.fixture(params=["json", "memory", "dual"])
def repository(request, tmp_path):
    if request.param == "json":
        return MemoryStore(tmp_path / "memory")
    if request.param == "memory":
        return InMemoryMemoryStore()
    return DualWriteMemoryStore(
        MemoryStore(tmp_path / "json"),
        InMemoryMemoryStore(),
    )


def test_repository_satisfies_protocol(repository):
    assert isinstance(repository, MemoryRepository)


def test_write_recall_and_scope_isolation(repository, sample_extraction):
    result = repository.write(
        "patient-a",
        sample_extraction,
        "case-1",
        actor="doctor:1",
        source_type="doctor_approved",
    )
    assert result.written is True

    memory = repository.recall("patient-a", query="高血压")
    assert "高血压" in memory.diagnoses
    assert "阿司匹林肠溶片" in memory.medications
    assert repository.recall("patient-b").is_empty


def test_write_is_idempotent_per_case(repository, sample_extraction):
    assert repository.write("patient-a", sample_extraction, "case-1").written is True
    repeat = repository.write("patient-a", sample_extraction, "case-1")
    assert repeat.written is False


def test_placeholder_values_are_filtered(repository, sample_extraction):
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.allergies = ["无", "青霉素", "青霉素", ""]

    repository.write("patient-a", extraction, "case-1")

    assert repository.recall("patient-a").allergies == ["青霉素"]


def test_write_from_dict_rejects_invalid_payload(repository):
    result = repository.write_from_dict(
        "patient-a", {"past_history": "not-an-object"}, "case-1"
    )
    assert result.written is False
    assert "无法解析" in result.message


def test_write_from_dict_accepts_valid_payload(repository, sample_extraction):
    result = repository.write_from_dict(
        "patient-a",
        sample_extraction.model_dump(mode="json"),
        "case-1",
        actor="doctor:1",
        source_type="doctor_approved",
    )
    assert result.written is True


def test_default_memory_backend_is_json(settings):
    assert settings.memory_backend == "json"


def test_dual_write_writes_secondary(tmp_path, sample_extraction):
    primary = MemoryStore(tmp_path / "json")
    secondary = InMemoryMemoryStore()
    repository = DualWriteMemoryStore(primary, secondary)

    assert repository.write("patient-a", sample_extraction, "case-1").written is True

    assert primary.recall("patient-a").diagnoses
    assert secondary.recall("patient-a").diagnoses


def test_dual_write_secondary_failure_does_not_block_primary(tmp_path, sample_extraction):
    class BrokenMemoryStore(InMemoryMemoryStore):
        def write(self, *args, **kwargs):
            raise RuntimeError("postgres 不可用")

    primary = MemoryStore(tmp_path / "json")
    repository = DualWriteMemoryStore(primary, BrokenMemoryStore())

    result = repository.write("patient-a", sample_extraction, "case-1")

    assert result.written is True
    assert "高血压" in primary.recall("patient-a").diagnoses


def test_prompt_includes_pending_conflicts():
    from med_agent.schemas.memory import MemoryConflict, PatientMemory

    memory = PatientMemory(
        scope_id="patient-a",
        conflicts=[
            MemoryConflict(
                conflict_id="conflict-1",
                category="allergy",
                created_at="2026-01-01T10:00:00+08:00",
                summary="既往过敏“青霉素”，本次记录“否认药物过敏”，需医生裁决。",
            )
        ],
    )

    prompt = memory.to_prompt()

    assert "待确认记忆冲突" in prompt
    assert "青霉素" in prompt


def _dual_store(tmp_path, **kwargs):
    return DualWriteMemoryStore(
        MemoryStore(tmp_path / "json"),
        InMemoryMemoryStore(),
        **kwargs,
    )


def _with_extra_medication(sample_extraction):
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.medications.append(Medication(name="美托洛尔"))
    return extraction


def test_shadow_read_records_match(tmp_path, sample_extraction):
    repository = _dual_store(tmp_path)
    repository.write("patient-a", sample_extraction, "case-1")

    repository.recall("patient-a")

    stats = repository.shadow_stats.snapshot()
    assert stats["total"] == 1
    assert stats["matched"] == 1
    assert stats["mismatched"] == 0


def test_shadow_read_detects_divergence(tmp_path, sample_extraction):
    repository = _dual_store(tmp_path)
    repository.write("patient-a", sample_extraction, "case-1")
    repository.primary.write(
        "patient-a",
        _with_extra_medication(sample_extraction),
        "case-2",
    )

    memory = repository.recall("patient-a")

    assert "美托洛尔" in memory.medications
    stats = repository.shadow_stats.snapshot()
    assert stats["mismatched"] == 1
    assert "medications" in stats["last_diff"]
    assert stats["last_diff"]["medications"]["only_primary"] == 1


def test_shadow_read_can_prefer_postgres(tmp_path, sample_extraction):
    repository = _dual_store(tmp_path, read_source="postgres")
    repository.write("patient-a", sample_extraction, "case-1")
    repository.secondary.write(
        "patient-a",
        _with_extra_medication(sample_extraction),
        "case-2",
    )

    memory = repository.recall("patient-a")

    assert "美托洛尔" in memory.medications


def test_shadow_read_tenant_canary(tmp_path, sample_extraction):
    repository = _dual_store(
        tmp_path,
        read_source="json",
        tenant_id="tenant-a",
        read_tenants=("tenant-a",),
    )
    repository.write("patient-a", sample_extraction, "case-1")
    repository.secondary.write(
        "patient-a",
        _with_extra_medication(sample_extraction),
        "case-2",
    )

    memory = repository.recall("patient-a")

    assert "美托洛尔" in memory.medications


def test_shadow_read_falls_back_when_postgres_fails(tmp_path, sample_extraction):
    class BrokenReadStore(InMemoryMemoryStore):
        def recall(self, *args, **kwargs):
            raise RuntimeError("postgres 不可用")

    repository = DualWriteMemoryStore(
        MemoryStore(tmp_path / "json"),
        BrokenReadStore(),
    )
    repository.write("patient-a", sample_extraction, "case-1")

    memory = repository.recall("patient-a")

    assert "高血压" in memory.diagnoses
    stats = repository.shadow_stats.snapshot()
    assert stats["errors"] == 1
    assert stats["matched"] == 0
