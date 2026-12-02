"""人工复核条目的指南证据增强。

只做检索与引用装配，不生成临床结论，也不改变复核路由。
检索失败时返回空证据，绝不阻断入队。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .config import get_settings
from .rag.assembly import build_citations
from .rag.retriever import get_retriever
from .schemas.emr import EMRExtraction
from .schemas.review import ReviewEvidence
from .schemas.validation import ValidationReport

logger = logging.getLogger(__name__)


def build_review_query(
    extraction: EMRExtraction,
    report: ValidationReport,
    *,
    max_chars: int = 400,
) -> str:
    """从诊断、用药、过敏和差异原因构造检索查询。"""
    terms: list[str] = []
    for condition in extraction.past_history.conditions:
        if condition.present and condition.name:
            terms.append(condition.name)
    for medication in extraction.past_history.medications:
        if medication.name:
            terms.append(medication.name)
    for allergy in extraction.past_history.allergies:
        if allergy:
            terms.append(allergy)
    for diff in report.diffs[:8]:
        if diff.reason:
            terms.append(diff.reason)

    query = " ".join(dict.fromkeys(terms)).strip()
    if not query:
        query = "心血管 指南 建议"
    return query[:max_chars]


def collect_review_evidence(
    extraction: EMRExtraction,
    report: ValidationReport,
    *,
    top_k: int | None = None,
    retriever_factory: Callable[[], Any] | None = None,
) -> ReviewEvidence:
    settings = get_settings()
    if not settings.review_evidence_enabled:
        return ReviewEvidence()

    query = build_review_query(extraction, report)
    try:
        retriever = (retriever_factory or get_retriever)()
        result = retriever.retrieve(
            query,
            top_k=top_k or settings.review_evidence_top_k,
            latest_only=True,
        )
        citations = build_citations(
            result.chunks,
            list(range(1, len(result.chunks) + 1)),
        )
        return ReviewEvidence(
            query=query,
            low_confidence=result.low_confidence,
            citations=citations,
        )
    except Exception as exc:  # noqa: BLE001 - 指南增强不能阻断复核
        logger.warning("复核指南证据检索失败：%s", exc)
        return ReviewEvidence(query=query)
