"""工具输入/输出 Schema。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ToolStatus = Literal["ok", "empty", "timeout", "invalid_response", "error"]


class ToolEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tool: str
    status: ToolStatus
    message: str = ""
    latency_ms: float = 0.0


class TermMapping(BaseModel):
    model_config = ConfigDict(extra="ignore")

    term: str
    standard_name: str | None = None
    code: str | None = None
    status: Literal["mapped", "needs_manual_coding"] = "needs_manual_coding"
    confidence: float = 0.0
    note: str | None = None


class DrugInteractionFinding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    drugs: list[str] = Field(default_factory=list)
    severity: Literal["critical", "major", "minor"] = "major"
    mechanism: str = ""
    recommendation: str = ""
    source: str = "本地药物相互作用表"
