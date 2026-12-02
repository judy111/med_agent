"""分层多智能体的统一合同。

设计原则：
- L1 协调层与 L2 工具层之间只通过强类型合同通信；
- 工具可以失败，失败必须表达为状态码，而不是抛裸异常；
- 每个结果都携带证据、置信度、指标，便于合并与审计。
"""

from __future__ import annotations

from enum import StrEnum
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolStatus(StrEnum):
    OK = "ok"
    EMPTY = "empty"
    PARTIAL = "partial"
    TIMEOUT = "timeout"
    INVALID = "invalid"
    ERROR = "error"
    ESCALATE = "escalate"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class AgentBudget(BaseModel):
    model_config = ConfigDict(extra="ignore")

    max_prompt_tokens: int = 48_000
    timeout_s: float = 120.0
    retries: int = 0
    max_parallel: int = 1


class AgentMetrics(BaseModel):
    model_config = ConfigDict(extra="ignore")

    duration_ms: float = 0.0
    estimated_tokens: int = 0
    attempts: int = 1
    model: str | None = None
    prompt_version: str | None = None


class ToolSpec(BaseModel):
    """工具能力声明，供注册表和协调层使用。"""

    model_config = ConfigDict(extra="ignore")

    name: str
    kind: Literal["deterministic", "llm", "external"]
    risk: RiskLevel = RiskLevel.LOW
    timeout_s: float = 120.0
    max_prompt_tokens: int = 48_000
    idempotent: bool = True


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: ToolStatus = ToolStatus.OK
    output: Any = None
    message: str = ""
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    confidence: dict[str, float] = Field(default_factory=dict)
    issues: list[dict[str, Any]] = Field(default_factory=list)
    escalate: bool = False
    metrics: AgentMetrics = Field(default_factory=AgentMetrics)

    @property
    def ok(self) -> bool:
        return self.status in {
            ToolStatus.OK,
            ToolStatus.EMPTY,
            ToolStatus.PARTIAL,
        }


class AgentTask(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task_id: str
    case_id: str
    capability: str
    payload: dict[str, Any] = Field(default_factory=dict)
    budget: AgentBudget = Field(default_factory=AgentBudget)
    risk: RiskLevel = RiskLevel.LOW


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task_id: str
    capability: str
    status: ToolStatus
    output: Any = None
    message: str = ""
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    confidence: dict[str, float] = Field(default_factory=dict)
    issues: list[dict[str, Any]] = Field(default_factory=list)
    escalate: bool = False
    tools: list[ToolResult] = Field(default_factory=list)
    metrics: AgentMetrics = Field(default_factory=AgentMetrics)

    @property
    def ok(self) -> bool:
        return self.status in {
            ToolStatus.OK,
            ToolStatus.EMPTY,
            ToolStatus.PARTIAL,
        }


def elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 1)
