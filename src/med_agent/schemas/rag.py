"""指南 RAG 的数据结构。"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class GuidelineChunk(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    text: str
    guideline: str
    guideline_family: str | None = None
    year: int | None = None
    society: str | None = None
    section: str | None = None
    page: str | None = None
    source_url: str | None = None
    recommendation_class: str | None = None
    evidence_level: str | None = None
    score: float = 0.0


class Citation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    chunk_id: str
    guideline: str
    guideline_family: str | None = None
    year: int | None = None
    section: str | None = None
    page: str | None = None
    source_url: str | None = None
    recommendation_class: str | None = None
    evidence_level: str | None = None
    quote: str


class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra="ignore")

    answer: str = Field(description="基于指南片段的中文回答，结论后用 [1] 形式标注引用")
    used_citation_ids: list[int] = Field(
        default_factory=list, description="回答中实际使用的片段编号"
    )
    insufficient_evidence: bool = Field(
        default=False, description="检索片段不足以回答时为 true"
    )


class RAGState(TypedDict, total=False):
    query: str
    patient_id: str | None
    patient_context: str
    history_context: str
    rewritten_query: str
    top_k: int
    latest_only: bool
    chunks: list[GuidelineChunk]
    retrieval_confidence: float
    low_retrieval_confidence: bool
    retrieval_method: str
    answer: RAGAnswer
    citations: list[Citation]
    trace: Annotated[list[dict], operator.add]
