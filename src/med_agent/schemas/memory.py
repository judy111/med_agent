"""患者维度记忆（scope 隔离）。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MemoryCategory = Literal["allergy", "diagnosis", "medication", "surgery"]
MemoryStatus = Literal["active", "resolved", "negated", "uncertain", "conflict"]
MemorySource = Literal["auto_final", "doctor_approved", "legacy", "manual"]


class MemoryItem(BaseModel):
    """生产级记忆条目：带来源、状态和有效期，可审计。"""

    model_config = ConfigDict(extra="ignore")

    item_id: str
    category: MemoryCategory
    identity_key: str
    display_value: str
    status: MemoryStatus = "active"
    confidence: float | None = None
    source_case_id: str | None = None
    source_type: MemorySource = "auto_final"
    source_quote: str | None = None
    first_seen_at: str
    last_seen_at: str
    valid_from: str | None = None
    valid_to: str | None = None
    version: int = 1


class MemoryConflict(BaseModel):
    """两条记忆冲突时的待裁决记录。"""

    model_config = ConfigDict(extra="ignore")

    conflict_id: str
    item_id: str | None = None
    category: MemoryCategory
    existing_value: dict[str, Any] = Field(default_factory=dict)
    incoming_value: dict[str, Any] = Field(default_factory=dict)
    source_case_id: str | None = None
    status: Literal["pending", "approved", "rejected"] = "pending"
    created_at: str
    summary: str = ""
    resolved_by: str | None = None
    resolved_at: str | None = None


class PatientMemory(BaseModel):
    model_config = ConfigDict(extra="ignore")

    scope_id: str
    allergies: list[str] = Field(default_factory=list)
    diagnoses: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    conflicts: list[MemoryConflict] = Field(default_factory=list)
    updated_at: str | None = None
    case_ids: list[str] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (
            self.allergies
            or self.diagnoses
            or self.medications
            or self.conflicts
        )

    @staticmethod
    def _render_values(values: list[str], max_items: int) -> str:
        if max_items <= 0 or len(values) <= max_items:
            return "、".join(values)
        omitted = len(values) - max_items
        return (
            "、".join(values[-max_items:])
            + f"（仅显示最近 {max_items} 项，另有 {omitted} 项从略）"
        )

    def to_clinical_context(self, max_items: int = 10) -> str:
        """给指南问答用的紧凑患者背景，不包含提示性说明。"""

        def clip(values: list[str]) -> list[str]:
            if max_items > 0 and len(values) > max_items:
                return values[-max_items:]
            return values

        if self.is_empty:
            return ""
        parts: list[str] = []
        if self.diagnoses:
            parts.append("诊断：" + "、".join(clip(self.diagnoses)))
        if self.allergies:
            parts.append("过敏：" + "、".join(self.allergies))
        if self.medications:
            parts.append("用药：" + "、".join(clip(self.medications)))
        return "；".join(parts)

    def to_prompt(self, max_items: int = 20) -> str:
        if self.is_empty:
            return "（无历史约束）"
        parts: list[str] = []
        if self.allergies:
            # 过敏史是硬约束，不做截断；规则层仍会用完整记忆交叉核对。
            parts.append(
                "- 过敏史（硬约束）："
                + "、".join(self.allergies)
                + "。本次出现任何相关药物时必须核对是否属于过敏类别。"
            )
        if self.diagnoses:
            parts.append(
                "- 既往确诊诊断："
                + self._render_values(self.diagnoses, max_items)
                + "。"
            )
        if self.medications:
            parts.append(
                "- 既往记录用药："
                + self._render_values(self.medications, max_items)
                + "。"
            )
        if self.conflicts:
            parts.append("- 待确认记忆冲突（不得直接当作事实，须医生裁决）：")
            for conflict in self.conflicts[:5]:
                parts.append(f"  - {conflict.summary or conflict.category}")
        parts.append("注意：以上来自既往 scope 记忆，不是本次对话；只用于核对冲突，不能当作本次事实依据。")
        return "\n".join(parts)


class MemoryWriteResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    written: bool = False
    scope_id: str | None = None
    additions: dict[str, list[str]] = Field(default_factory=dict)
    conflicts: list[MemoryConflict] = Field(default_factory=list)
    message: str = ""
