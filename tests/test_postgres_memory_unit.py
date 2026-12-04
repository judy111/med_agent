"""Postgres 后端的纯逻辑测试：不连接数据库。"""

from __future__ import annotations

from datetime import UTC, datetime

from med_agent.postgres_memory import PostgresMemoryStore


def _store() -> PostgresMemoryStore:
    return PostgresMemoryStore("postgresql://unused", "tenant-a")


def test_candidates_skip_absent_conditions(sample_extraction):
    now = datetime(2026, 1, 1, tzinfo=UTC)
    candidates = list(_store()._candidates(sample_extraction, now=now))

    diagnoses = [item for item in candidates if item.category == "diagnosis"]
    assert [item.display_value for item in diagnoses] == ["高血压"]

    medications = [item for item in candidates if item.category == "medication"]
    assert {item.display_value for item in medications} == {
        "氨氯地平",
        "阿司匹林肠溶片",
        "阿托伐他汀",
    }
    assert all(item.identity_key for item in candidates)


def test_candidates_filter_placeholders_and_duplicates(sample_extraction):
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.allergies = ["无", "青霉素", "青霉素", ""]

    candidates = list(
        _store()._candidates(extraction, now=datetime(2026, 1, 1, tzinfo=UTC))
    )
    allergies = [item for item in candidates if item.category == "allergy"]

    assert [item.display_value for item in allergies] == ["青霉素"]
    assert len(allergies) == 1
