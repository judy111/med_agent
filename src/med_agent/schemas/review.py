"""人工复核队列条目。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .rag import Citation
from .validation import FieldDiff

ReviewStatus = Literal["pending", "approved", "rejected"]


class ReviewEvidence(BaseModel):
    """人工复核时附带的指南证据，只做参考，不改变复核结论。"""

    model_config = ConfigDict(extra="ignore")

    query: str = ""
    low_confidence: bool = False
    citations: list[Citation] = Field(default_factory=list)


class ReviewItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    item_id: str
    created_at: str
    patient_scope: str | None = None
    case_id: str | None = None
    reason: str
    high_risk_fields: list[str] = Field(default_factory=list)
    diffs: list[FieldDiff] = Field(default_factory=list)
    record_markdown: str = ""
    extraction: dict = Field(default_factory=dict)
    guideline_evidence: ReviewEvidence = Field(default_factory=ReviewEvidence)
    status: ReviewStatus = "pending"
    resolved_at: str | None = None
