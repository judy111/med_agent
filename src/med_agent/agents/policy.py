"""L0 受限自治策略。

L0 拥有控制流，但不拥有风险决策权：
- 风险策略只能升级，不能降级；
- 阶段集合有限；
- 重抽轮次和字段数有硬上限；
- 人工复核是强制终态出口。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings
from ..schemas.validation import ValidationReport


@dataclass(frozen=True)
class SupervisorDecision:
    stage: str
    reason: str
    policy: str = "deterministic-v1"
    risk_veto: bool = False


class SupervisorPolicy:
    def __init__(self, settings: Settings):
        self.settings = settings

    def decide_after_validation(
        self,
        report: ValidationReport,
        reextract_round: int,
    ) -> SupervisorDecision:
        # 风险否决：即使报告动作不是 human_review，也不允许自动定稿。
        if report.high_risk_unsupported:
            return SupervisorDecision(
                stage="human_review",
                reason="high_risk_unsupported",
                risk_veto=True,
            )

        action = report.recommended_action
        if action != "re_extract":
            return SupervisorDecision(stage=action, reason="recommended_action")

        reextract_fields = [
            diff for diff in report.diffs if diff.suggested_action == "re_extract"
        ]
        if len(reextract_fields) > self.settings.max_reextract_fields:
            return SupervisorDecision(
                stage="human_review",
                reason="too_many_reextract_fields",
            )
        if reextract_round < self.settings.max_reextract_rounds:
            return SupervisorDecision(
                stage="re_extract",
                reason="bounded_retry",
            )
        return SupervisorDecision(
            stage="human_review",
            reason="reextract_round_limit",
        )

    def decide_after_reextract(self, reextract_failed: bool) -> SupervisorDecision:
        if reextract_failed:
            return SupervisorDecision(
                stage="human_review",
                reason="reextract_failed",
            )
        return SupervisorDecision(stage="retry", reason="reextract_succeeded")
