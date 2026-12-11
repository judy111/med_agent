"""规则结论与 LLM 异议的裁决。

原则：
- 规则问题永不因 LLM 异议而删除，只标记 ``disputed``；
- 只有反证 quote 通过原文回溯，并且对应规则类型存在确定性复核时，
  才允许降低严重度；
- 高危字段即使反证成立也不自动降级，仍由人工复核。
"""

from __future__ import annotations

import re
from typing import Any

from ..metrics import RULE_DISPUTES_TOTAL
from ..schemas.emr import EMRExtraction
from ..schemas.validation import (
    LLMValidationResult,
    Severity,
    ValidationIssue,
    is_high_risk_field,
)
from .aliases import allergy_class_members, condition_equivalence_class
from .drug_matcher import get_drug_lexicon
from .evidence import quote_matches_dialogue
from .numeric import (
    contains_numeric_value,
    dose_matches_text,
    frequency_canonical,
    frequency_variants,
    normalize_for_match,
    route_canonical,
    route_variants,
)

_SEVERITY_DOWNGRADE: dict[str, Severity] = {
    "critical": "major",
    "major": "minor",
    "minor": "info",
    "info": "info",
}

# 只有这些规则类型能做确定性复核；其他类型只记录异议，不降级。
_RECHECKABLE_TYPES = {
    "drug_not_in_source",
    "dose_not_in_source",
    "frequency_not_in_source",
    "route_not_in_source",
    "duration_not_in_source",
    "condition_not_in_source",
    "allergy_not_in_source",
    "numeric_not_in_source",
}

_SEGMENT_RE = re.compile(r"([A-Za-z_]+)(?:\[(\d+)\])?")


def _resolve_field(extraction: EMRExtraction, field: str) -> Any:
    """按字段路径读取抽取结果中的值；路径不可解析时返回 None。"""
    current: Any = extraction
    for segment in field.split("."):
        match = _SEGMENT_RE.fullmatch(segment)
        if not match or isinstance(current, (list, tuple, str)):
            return None
        name, index = match.group(1), match.group(2)
        if not hasattr(current, name):
            return None
        current = getattr(current, name)
        if index is not None:
            if not isinstance(current, (list, tuple)):
                return None
            try:
                current = current[int(index)]
            except (IndexError, KeyError, TypeError):
                return None
        if current is None:
            return None
    return current


def _string_value(extraction: EMRExtraction, field: str) -> str | None:
    value = _resolve_field(extraction, field)
    if isinstance(value, str):
        return value
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else None


def _drug_supported_by_quote(drug: str, quote: str) -> bool:
    lexicon = get_drug_lexicon()
    generic = lexicon.resolve(drug)
    if any(mention.generic == generic for mention in lexicon.find_mentions(quote)):
        return True
    normalized_drug = normalize_for_match(drug)
    return bool(normalized_drug and normalized_drug in normalize_for_match(quote))


def _condition_supported_by_quote(name: str, quote: str) -> bool:
    normalized_quote = normalize_for_match(quote)
    return any(
        member and member in normalized_quote
        for member in condition_equivalence_class(name)
    )


def _allergy_supported_by_quote(allergy: str, quote: str) -> bool:
    normalized_quote = normalize_for_match(quote)
    return any(
        normalize_for_match(member) in normalized_quote
        for member in allergy_class_members(allergy)
        if member
    )


def _counter_evidence_supports(
    issue: ValidationIssue,
    extraction: EMRExtraction | None,
    quote: str,
) -> bool:
    if extraction is None or issue.type not in _RECHECKABLE_TYPES or not quote:
        return False
    value = _string_value(extraction, issue.field)
    if not value:
        return False

    if issue.type == "drug_not_in_source":
        return _drug_supported_by_quote(value, quote)
    if issue.type == "dose_not_in_source":
        return dose_matches_text(value, quote)
    if issue.type == "frequency_not_in_source":
        canonical = frequency_canonical(value)
        variants = frequency_variants(canonical) | {value}
        normalized_quote = normalize_for_match(quote)
        return any(
            normalize_for_match(variant) in normalized_quote
            for variant in variants
            if variant
        )
    if issue.type == "route_not_in_source":
        canonical = route_canonical(value)
        variants = route_variants(canonical) | {value}
        normalized_quote = normalize_for_match(quote)
        return any(
            normalize_for_match(variant) in normalized_quote
            for variant in variants
            if variant
        )
    if issue.type == "duration_not_in_source":
        normalized_value = normalize_for_match(value)
        return bool(normalized_value and normalized_value in normalize_for_match(quote))
    if issue.type == "condition_not_in_source":
        return _condition_supported_by_quote(value, quote)
    if issue.type == "allergy_not_in_source":
        return _allergy_supported_by_quote(value, quote)
    if issue.type == "numeric_not_in_source":
        return contains_numeric_value(quote, value)
    return False


def apply_adjudications(
    issues: list[ValidationIssue],
    llm_result: LLMValidationResult,
    *,
    dialogue_text: str,
    extraction: EMRExtraction | None = None,
) -> list[ValidationIssue]:
    """把 LLM 的异议合并到规则 issue 上，返回更新后的副本列表。

    不删除任何规则问题；``disputed`` 一定保留，``severity`` 只有满足
    原文回溯 + 确定性复核且字段非高危时才降一级。
    """
    disagreements = {
        (item.field, item.rule_type): item
        for item in llm_result.adjudications
        if item.verdict == "disagree"
    }
    if not disagreements:
        return list(issues)

    updated_issues: list[ValidationIssue] = []
    for issue in issues:
        adjudication = disagreements.get((issue.field, issue.type))
        if adjudication is None:
            updated_issues.append(issue)
            continue

        quote = (adjudication.counter_quote or "").strip()
        evidence_verified = bool(quote) and quote_matches_dialogue(quote, dialogue_text)
        supported = evidence_verified and _counter_evidence_supports(
            issue, extraction, quote
        )
        if not evidence_verified:
            outcome = "quote_untraceable"
        elif not supported:
            outcome = "quote_traceable_no_recheck"
        elif is_high_risk_field(issue.field):
            outcome = "verified_high_risk"
        else:
            outcome = "verified_downgraded"
        RULE_DISPUTES_TOTAL.inc({"rule_type": issue.type, "outcome": outcome})

        updated = issue.model_copy(deep=True)
        updated.disputed = True
        updated.dispute_reason = adjudication.rationale or "校验 Agent 对规则结论提出异议。"
        updated.dispute_quote = quote or None
        updated.dispute_quote_traceable = evidence_verified
        updated.dispute_verified = supported
        updated.original_severity = issue.severity
        if supported and not is_high_risk_field(issue.field):
            updated.severity = _SEVERITY_DOWNGRADE[issue.severity]
        updated_issues.append(updated)
    return updated_issues
