"""L0 CaseSupervisor。

当前实现是确定性、受限自治的监督者：
- 只通过 SupervisorPolicy 做阶段路由；
- 不直接调用 L2 工具；
- 不修改风险策略和终止条件；
- LLM planner 只保留扩展位，默认不启用。
"""

from __future__ import annotations

from ..config import Settings
from ..schemas.validation import ValidationReport
from .policy import SupervisorDecision, SupervisorPolicy


class CaseSupervisor:
    def __init__(self, settings: Settings):
        self.policy = SupervisorPolicy(settings)

    def next_after_validation(
        self,
        report: ValidationReport,
        reextract_round: int,
    ) -> SupervisorDecision:
        return self.policy.decide_after_validation(report, reextract_round)

    def next_after_reextract(self, reextract_failed: bool) -> SupervisorDecision:
        return self.policy.decide_after_reextract(reextract_failed)
