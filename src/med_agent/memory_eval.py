"""纵向多就诊记忆评测。

数据集按患者组织多次就诊，依次写入同一 scope，检查：
- 记忆召回 P/R/F1（跨次累积后不应丢失或串患者）；
- 冲突检出率与医生可见覆盖率（需要支持冲突的后端）；
- 重复写入率（同一 case 重放应幂等）；
- 跨患者泄漏数。

只使用合成数据，报告中的值仅用于评测，不代表真实患者。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .memory import MemoryRepository
from .schemas.memory import MemoryConflict
from .validation.numeric import normalize_for_match

DEFAULT_CASES_PATH = (
    Path(__file__).resolve().parent / "data" / "eval" / "memory_cases.json"
)
_CATEGORY_FIELDS = (
    ("allergies", "allergies"),
    ("diagnoses", "diagnoses"),
    ("medications", "medications"),
)


def load_memory_cases(path: Path | None = None) -> dict[str, Any]:
    path = path or DEFAULT_CASES_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def _normalized(values: list[str] | None) -> set[str]:
    return {
        normalized
        for value in values or []
        if (normalized := normalize_for_match(str(value)))
    }


def _conflict_key(conflict: MemoryConflict) -> tuple[str, str]:
    action = str((conflict.incoming_value or {}).get("action") or "unknown")
    return conflict.category, action


def _expected_conflict_key(item: dict[str, Any]) -> tuple[str, str]:
    return str(item.get("category", "")), str(item.get("action", ""))


def _ratio(numerator: float, denominator: float) -> float:
    if not denominator:
        return 1.0
    return round(float(numerator) / float(denominator), 4)


def _f1(precision: float, recall: float) -> float:
    if precision + recall <= 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def _compare_visit(
    expected: dict[str, list[str]],
    memory,
) -> dict[str, Any]:
    detail: dict[str, Any] = {}
    totals = {"tp": 0, "fp": 0, "fn": 0}
    for field, _ in _CATEGORY_FIELDS:
        expected_values = _normalized(expected.get(field))
        actual_values = _normalized(getattr(memory, field))
        tp = len(expected_values & actual_values)
        fp = len(actual_values - expected_values)
        fn = len(expected_values - actual_values)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        detail[field] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "missing": sorted(expected_values - actual_values),
            "unexpected": sorted(actual_values - expected_values),
        }
    precision = _ratio(totals["tp"], totals["tp"] + totals["fp"])
    recall = _ratio(totals["tp"], totals["tp"] + totals["fn"])
    return {
        **totals,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "categories": detail,
    }


def evaluate_memory_cases(
    cases: dict[str, Any],
    store: MemoryRepository,
    *,
    actor: str = "memory-eval",
    source_type: str = "auto_final",
) -> dict[str, Any]:
    """对数据集执行写入/召回/重放，返回可 JSON 序列化的报告。"""
    supports_conflicts = callable(getattr(store, "list_conflicts", None))
    patients = cases.get("patients") or []

    expected_by_patient: dict[str, set[str]] = {}
    for patient in patients:
        scope_id = str(patient["scope_id"])
        visits = patient.get("visits") or []
        expected = (visits[-1].get("expected_after") if visits else {}) or {}
        values: set[str] = set()
        for field, _ in _CATEGORY_FIELDS:
            values |= _normalized(expected.get(field))
        expected_by_patient[scope_id] = values

    totals = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "visits": 0,
        "additions": 0,
        "replayed_additions": 0,
        "conflicts_expected": 0,
        "conflicts_detected": 0,
        "conflicts_surfaced": 0,
        "conflicts_false_positives": 0,
        "leakage": 0,
    }
    patient_reports: list[dict[str, Any]] = []

    for patient in patients:
        scope_id = str(patient["scope_id"])
        visit_reports: list[dict[str, Any]] = []
        final_memory = None
        for visit in patient.get("visits") or []:
            case_id = visit.get("case_id")
            extraction = visit.get("extraction") or {}
            result = store.write_from_dict(
                scope_id,
                extraction,
                case_id,
                actor=actor,
                source_type=source_type,
            )
            memory = store.recall(scope_id, query=None)
            final_memory = memory
            comparison = _compare_visit(
                visit.get("expected_after") or {},
                memory,
            )
            totals["tp"] += comparison["tp"]
            totals["fp"] += comparison["fp"]
            totals["fn"] += comparison["fn"]

            additions = sum(len(values) for values in (result.additions or {}).values())
            totals["additions"] += additions

            replay = store.write_from_dict(
                scope_id,
                extraction,
                case_id,
                actor=actor,
                source_type=source_type,
            )
            replayed_additions = sum(
                len(values) for values in (replay.additions or {}).values()
            )
            totals["replayed_additions"] += replayed_additions

            expected_conflicts = [
                _expected_conflict_key(item)
                for item in visit.get("expected_conflicts") or []
            ]
            detected_conflicts = [_conflict_key(item) for item in result.conflicts]
            surfaced_conflicts: list[tuple[str, str]] = []
            if supports_conflicts:
                pending = store.list_conflicts(scope_id, status="pending")  # type: ignore[attr-defined]
                surfaced_conflicts = [_conflict_key(item) for item in pending]

            totals["visits"] += 1
            totals["conflicts_expected"] += len(expected_conflicts)
            totals["conflicts_detected"] += len(
                set(expected_conflicts) & set(detected_conflicts)
            )
            totals["conflicts_surfaced"] += len(
                set(expected_conflicts) & set(surfaced_conflicts)
            )
            totals["conflicts_false_positives"] += len(
                set(detected_conflicts) - set(expected_conflicts)
            )

            visit_reports.append(
                {
                    "case_id": case_id,
                    "items": comparison,
                    "conflicts": {
                        "evaluated": supports_conflicts,
                        "expected": [list(item) for item in expected_conflicts],
                        "detected": [list(item) for item in detected_conflicts],
                        "surfaced": [list(item) for item in surfaced_conflicts],
                    },
                    "replayed_additions": replayed_additions,
                }
            )

        leakage = 0
        if final_memory is not None:
            others: set[str] = set()
            for other_scope, values in expected_by_patient.items():
                if other_scope != scope_id:
                    others |= values
            own = expected_by_patient[scope_id]
            actual: set[str] = set()
            for field, _ in _CATEGORY_FIELDS:
                actual |= _normalized(getattr(final_memory, field))
            leakage = len((actual & others) - own)
        totals["leakage"] += leakage
        patient_reports.append(
            {
                "scope_id": scope_id,
                "leakage": leakage,
                "visits": visit_reports,
            }
        )

    precision = _ratio(totals["tp"], totals["tp"] + totals["fp"])
    recall = _ratio(totals["tp"], totals["tp"] + totals["fn"])
    duplicate_rate = _ratio(
        totals["replayed_additions"],
        max(1, totals["additions"]),
    )
    summary = {
        "patients": len(patients),
        "visits": totals["visits"],
        "recall_tp": totals["tp"],
        "recall_fp": totals["fp"],
        "recall_fn": totals["fn"],
        "recall_precision": precision,
        "recall_recall": recall,
        "recall_f1": _f1(precision, recall),
        "conflicts_evaluated": supports_conflicts,
        "conflicts_expected": totals["conflicts_expected"],
        "conflicts_detected": totals["conflicts_detected"],
        "conflict_detection_rate": (
            _ratio(totals["conflicts_detected"], totals["conflicts_expected"])
            if supports_conflicts
            else None
        ),
        "conflict_false_positives": totals["conflicts_false_positives"],
        "doctor_visible_coverage": (
            _ratio(totals["conflicts_surfaced"], totals["conflicts_expected"])
            if supports_conflicts
            else None
        ),
        "first_pass_additions": totals["additions"],
        "replayed_additions": totals["replayed_additions"],
        "duplicate_write_rate": duplicate_rate,
        "cross_patient_leakage": totals["leakage"],
    }
    return {"summary": summary, "patients": patient_reports}
