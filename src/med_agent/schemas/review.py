"""人工复核队列条目。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .rag import Citation
from .validation import FieldDiff

ReviewStatus = Literal["pending", "approved", "rejected"]
ReviewEditOperation = Literal["set", "remove"]
ReviewAuditAction = Literal["update", "approve", "reject"]


class ReviewEvidence(BaseModel):
    """人工复核时附带的指南证据，只做参考，不改变复核结论。"""

    model_config = ConfigDict(extra="ignore")

    query: str = ""
    low_confidence: bool = False
    citations: list[Citation] = Field(default_factory=list)


class ReviewFieldUpdate(BaseModel):
    """复核阶段的单字段修正请求。"""

    model_config = ConfigDict(extra="ignore")

    field: str = Field(min_length=1, max_length=200, description="字段路径")
    op: ReviewEditOperation = Field(default="set", description="set 或 remove")
    value: Any = Field(default=None, description="set 时的新值；remove 时忽略")


class ReviewFieldChange(BaseModel):
    """一条已应用的字段修正，用于审计。"""

    model_config = ConfigDict(extra="ignore")

    field: str
    operation: ReviewEditOperation = "set"
    old_value: Any = None
    new_value: Any = None


class ReviewAuditEntry(BaseModel):
    """复核内容的审计记录。"""

    model_config = ConfigDict(extra="ignore")

    at: str
    actor: str
    action: ReviewAuditAction
    note: str = ""
    changes: list[ReviewFieldChange] = Field(default_factory=list)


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
    original_record_markdown: str = ""
    original_extraction: dict = Field(default_factory=dict)
    updated_at: str | None = None
    updated_by: str | None = None
    audits: list[ReviewAuditEntry] = Field(default_factory=list)
