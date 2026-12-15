"""记忆运营告警。

告警按请求即时评估（Prometheus 抓取或运维接口触发），不启动后台线程：
- 召回错误率 / p95 延迟；
- 双写影子读差异率；
- 待裁决冲突积压。

所有信号只包含计数和固定标签，不输出患者 ID 或临床内容。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .config import Settings, get_settings
from .metrics import (
    MEMORY_RECALL_LATENCY_MS,
    MEMORY_RECALL_TOTAL,
    SESSION_RESUME_TOTAL,
)

Severity = Literal["warning", "critical"]


@dataclass(frozen=True)
class Alert:
    name: str
    severity: Severity
    message: str
    value: float | None = None
    threshold: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "severity": self.severity,
            "message": self.message,
            "value": self.value,
            "threshold": self.threshold,
        }


def _recall_error_rate() -> tuple[float | None, int]:
    samples = MEMORY_RECALL_TOTAL.snapshot()
    total = sum(samples.values())
    outcome_index = MEMORY_RECALL_TOTAL.label_names.index("outcome")
    errors = sum(
        value
        for key, value in samples.items()
        if key[outcome_index] == "error"
    )
    if total <= 0:
        return None, 0
    return errors / total, int(total)


def _shadow_snapshot(store: Any) -> dict | None:
    shadow = getattr(store, "shadow_stats", None)
    snapshot = getattr(shadow, "snapshot", None)
    if snapshot is None:
        return None
    try:
        return snapshot()
    except Exception:  # noqa: BLE001 - 告警采集失败不应影响主流程
        return None


def _conflict_backlog(store: Any) -> int | None:
    stats_fn = getattr(store, "stats", None)
    if stats_fn is None:
        return None
    try:
        stats = stats_fn(None)
    except Exception:  # noqa: BLE001
        return None
    conflicts = (stats or {}).get("conflicts") or {}
    pending = conflicts.get("pending")
    return int(pending) if pending is not None else 0


def evaluate_memory_alerts(
    store: Any = None,
    settings: Settings | None = None,
) -> list[Alert]:
    """评估当前指标，返回触发的告警列表。"""
    settings = settings or get_settings()
    alerts: list[Alert] = []
    if not settings.memory_alert_enabled:
        return alerts

    error_rate, recall_total = _recall_error_rate()
    if (
        error_rate is not None
        and recall_total >= settings.memory_alert_min_samples
        and error_rate > settings.memory_alert_error_rate
    ):
        alerts.append(
            Alert(
                name="memory_recall_error_rate",
                severity="critical",
                message=(
                    f"记忆召回错误率 {error_rate:.1%} 超过阈值 "
                    f"{settings.memory_alert_error_rate:.0%}"
                ),
                value=round(error_rate, 4),
                threshold=settings.memory_alert_error_rate,
            )
        )

    latency_count = sum(
        sample[2]
        for sample in MEMORY_RECALL_LATENCY_MS.snapshot().values()
    )
    p95 = MEMORY_RECALL_LATENCY_MS.percentile_all(0.95)
    if (
        p95 is not None
        and latency_count >= settings.memory_alert_min_samples
        and p95 > settings.memory_alert_recall_p95_ms
    ):
        alerts.append(
            Alert(
                name="memory_recall_p95_ms",
                severity="warning",
                message=(
                    f"记忆召回 p95 {p95:.0f}ms 超过阈值 "
                    f"{settings.memory_alert_recall_p95_ms:.0f}ms"
                ),
                value=round(p95, 2),
                threshold=settings.memory_alert_recall_p95_ms,
            )
        )

    if store is not None:
        shadow = _shadow_snapshot(store)
        if shadow is not None:
            total = int(shadow.get("total") or 0)
            mismatched = int(shadow.get("mismatched") or 0)
            if total >= settings.memory_alert_shadow_min_samples:
                mismatch_rate = mismatched / total
                if mismatch_rate > settings.memory_alert_shadow_mismatch_rate:
                    alerts.append(
                        Alert(
                            name="memory_shadow_mismatch_rate",
                            severity="warning",
                            message=(
                                f"影子读差异率 {mismatch_rate:.1%} 超过阈值 "
                                f"{settings.memory_alert_shadow_mismatch_rate:.0%}"
                                f"（{mismatched}/{total}）"
                            ),
                            value=round(mismatch_rate, 4),
                            threshold=settings.memory_alert_shadow_mismatch_rate,
                        )
                    )

        backlog = _conflict_backlog(store)
        if backlog is not None and backlog > settings.memory_alert_conflict_backlog:
            alerts.append(
                Alert(
                    name="memory_conflict_backlog",
                    severity="warning",
                    message=(
                        f"待裁决记忆冲突 {backlog} 条，超过阈值 "
                        f"{settings.memory_alert_conflict_backlog}"
                    ),
                    value=float(backlog),
                    threshold=float(settings.memory_alert_conflict_backlog),
                )
            )

    return alerts


def evaluate_session_alerts(
    service: Any = None,
    settings: Settings | None = None,
) -> list[Alert]:
    """评估会话运营告警：待复核积压与恢复失败率。"""
    settings = settings or get_settings()
    alerts: list[Alert] = []
    if not settings.session_alert_enabled or not settings.session_enabled:
        return alerts

    if service is not None:
        try:
            stats = service.stats() or {}
            waiting = int((stats.get("by_status") or {}).get("waiting_review", 0))
        except Exception:  # noqa: BLE001
            waiting = 0
        if waiting > settings.session_waiting_review_alert_threshold:
            alerts.append(
                Alert(
                    name="session_waiting_review_backlog",
                    severity="warning",
                    message=(
                        f"待复核会话 {waiting} 个，超过阈值 "
                        f"{settings.session_waiting_review_alert_threshold}"
                    ),
                    value=float(waiting),
                    threshold=float(settings.session_waiting_review_alert_threshold),
                )
            )

    samples = SESSION_RESUME_TOTAL.snapshot()
    total = sum(samples.values())
    outcome_index = SESSION_RESUME_TOTAL.label_names.index("outcome")
    errors = sum(
        value for key, value in samples.items() if key[outcome_index] == "error"
    )
    if total >= settings.session_resume_min_samples:
        rate = errors / total
        if rate > settings.session_resume_error_rate:
            alerts.append(
                Alert(
                    name="session_resume_error_rate",
                    severity="critical",
                    message=(
                        f"复核恢复失败率 {rate:.1%} 超过阈值 "
                        f"{settings.session_resume_error_rate:.0%}"
                        f"（{int(errors)}/{int(total)}）"
                    ),
                    value=round(rate, 4),
                    threshold=settings.session_resume_error_rate,
                )
            )
    return alerts
