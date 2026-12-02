"""患者维度记忆（scope 隔离）。"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PatientMemory(BaseModel):
    model_config = ConfigDict(extra="ignore")

    scope_id: str
    allergies: list[str] = Field(default_factory=list)
    diagnoses: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    updated_at: str | None = None
    case_ids: list[str] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (self.allergies or self.diagnoses or self.medications)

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
        parts.append("注意：以上来自既往 scope 记忆，不是本次对话；只用于核对冲突，不能当作本次事实依据。")
        return "\n".join(parts)


class MemoryWriteResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    written: bool = False
    scope_id: str | None = None
    additions: dict[str, list[str]] = Field(default_factory=dict)
    message: str = ""
