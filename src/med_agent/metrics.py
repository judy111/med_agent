"""进程内 Prometheus 指标注册表。

Phase 4 的指标聚合不引入额外依赖：计数器/直方图保存在进程内，
``/api/metrics`` 按 Prometheus 文本格式导出。多 worker 部署时每个
worker 独立计数，由 Prometheus 抓取端聚合。

注意：标签只能使用固定枚举（backend、outcome、route 模板等），
禁止把患者 ID、对话内容等 PHI 写进标签或日志。
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_BUCKETS: tuple[float, ...] = (
    5,
    10,
    25,
    50,
    100,
    250,
    500,
    1000,
    2500,
    5000,
)


def escape_label_value(value: str) -> str:
    """按 Prometheus 文本格式转义标签值。"""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace('"', '\\"')
    )


def _label_key(
    labels: Mapping[str, str] | None,
    label_names: tuple[str, ...],
) -> tuple[str, ...]:
    if not label_names:
        return ()
    labels = labels or {}
    return tuple(str(labels.get(name, "")) for name in label_names)


def _render_labels(
    label_names: Sequence[str],
    key: tuple[str, ...],
    *,
    extra: Mapping[str, str] | None = None,
) -> str:
    parts = [
        f'{name}="{escape_label_value(value)}"'
        for name, value in zip(label_names, key, strict=True)
    ]
    if extra:
        parts.extend(
            f'{name}="{escape_label_value(value)}"'
            for name, value in extra.items()
        )
    return "{" + ",".join(parts) + "}" if parts else ""


class Counter:
    """单调递增计数器。"""

    kind = "counter"

    def __init__(self, name: str, help_text: str, label_names: Sequence[str] = ()):
        self.name = name
        self.help = help_text
        self.label_names = tuple(label_names)
        self._values: dict[tuple[str, ...], float] = {}
        self._lock = threading.Lock()

    def inc(
        self,
        labels: Mapping[str, str] | None = None,
        amount: float = 1.0,
    ) -> None:
        key = _label_key(labels, self.label_names)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + float(amount)

    def snapshot(self) -> dict[tuple[str, ...], float]:
        with self._lock:
            return dict(self._values)

    def total(self, **match: str) -> float:
        """按标签过滤求和；未命中返回 0。"""
        positions = {
            self.label_names.index(name): value
            for name, value in match.items()
            if name in self.label_names
        }
        with self._lock:
            return sum(
                value
                for key, value in self._values.items()
                if all(key[index] == expected for index, expected in positions.items())
            )

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} {self.kind}"]
        with self._lock:
            items = sorted(self._values.items())
        for key, value in items:
            lines.append(
                f"{self.name}{_render_labels(self.label_names, key)} {value:g}"
            )
        return lines

    def reset(self) -> None:
        with self._lock:
            self._values.clear()


@dataclass
class _HistogramSample:
    counts: list[int] = field(default_factory=list)
    total: float = 0.0
    count: int = 0


class Histogram:
    """累积直方图；桶计数保持 Prometheus 的 ``le`` 累积语义。"""

    kind = "histogram"

    def __init__(
        self,
        name: str,
        help_text: str,
        label_names: Sequence[str] = (),
        *,
        buckets: Sequence[float] = DEFAULT_BUCKETS,
    ):
        self.name = name
        self.help = help_text
        self.label_names = tuple(label_names)
        self.buckets = tuple(sorted(float(item) for item in buckets))
        self._samples: dict[tuple[str, ...], _HistogramSample] = {}
        self._lock = threading.Lock()

    def observe(
        self,
        value: float,
        labels: Mapping[str, str] | None = None,
    ) -> None:
        value = float(value)
        key = _label_key(labels, self.label_names)
        with self._lock:
            sample = self._samples.get(key)
            if sample is None:
                sample = _HistogramSample(counts=[0] * len(self.buckets))
                self._samples[key] = sample
            sample.count += 1
            sample.total += value
            for index, upper in enumerate(self.buckets):
                if value <= upper:
                    sample.counts[index] += 1

    def snapshot(self) -> dict[tuple[str, ...], tuple[list[int], float, int]]:
        with self._lock:
            return {
                key: (list(sample.counts), sample.total, sample.count)
                for key, sample in self._samples.items()
            }

    @staticmethod
    def _quantile(
        buckets: Sequence[float],
        counts: Sequence[int],
        count: int,
        quantile: float,
    ) -> float | None:
        if count <= 0 or not buckets:
            return None
        target = max(0.0, min(1.0, quantile)) * count
        for upper, cumulative in zip(buckets, counts, strict=True):
            if cumulative >= target:
                return float(upper)
        return float(buckets[-1])

    def percentile(
        self,
        quantile: float,
        labels: Mapping[str, str] | None = None,
    ) -> float | None:
        key = _label_key(labels, self.label_names)
        with self._lock:
            sample = self._samples.get(key)
            if sample is None:
                return None
            counts = list(sample.counts)
            count = sample.count
        return self._quantile(self.buckets, counts, count, quantile)

    def percentile_all(self, quantile: float) -> float | None:
        """合并所有标签序列后计算分位数。"""
        merged = [0] * len(self.buckets)
        total_count = 0
        with self._lock:
            for sample in self._samples.values():
                total_count += sample.count
                for index, count in enumerate(sample.counts):
                    merged[index] += count
        return self._quantile(self.buckets, merged, total_count, quantile)

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} {self.kind}"]
        with self._lock:
            items = sorted(self._samples.items())
        for key, sample in items:
            for upper, cumulative in zip(self.buckets, sample.counts, strict=True):
                labels = _render_labels(
                    self.label_names,
                    key,
                    extra={"le": f"{upper:g}"},
                )
                lines.append(f"{self.name}_bucket{labels} {cumulative}")
            infinity = _render_labels(
                self.label_names,
                key,
                extra={"le": "+Inf"},
            )
            lines.append(f"{self.name}_bucket{infinity} {sample.count}")
            base = self.name + _render_labels(self.label_names, key)
            lines.append(f"{base}_sum {sample.total:g}")
            lines.append(f"{base}_count {sample.count}")
        return lines

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()


Metric = Counter | Histogram


class MetricsRegistry:
    def __init__(self) -> None:
        self._metrics: dict[str, Metric] = {}
        self._lock = threading.Lock()

    def counter(
        self,
        name: str,
        help_text: str,
        label_names: Sequence[str] = (),
    ) -> Counter:
        metric = Counter(name, help_text, label_names)
        self._register(metric)
        return metric

    def histogram(
        self,
        name: str,
        help_text: str,
        label_names: Sequence[str] = (),
        *,
        buckets: Sequence[float] = DEFAULT_BUCKETS,
    ) -> Histogram:
        metric = Histogram(name, help_text, label_names, buckets=buckets)
        self._register(metric)
        return metric

    def _register(self, metric: Metric) -> None:
        with self._lock:
            self._metrics[metric.name] = metric

    def render_prometheus(self) -> str:
        with self._lock:
            metrics = [self._metrics[name] for name in sorted(self._metrics)]
        lines: list[str] = []
        for metric in metrics:
            lines.extend(metric.render())
        return "\n".join(lines) + ("\n" if lines else "")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            metrics = dict(self._metrics)
        return {name: metric.snapshot() for name, metric in metrics.items()}

    def reset(self) -> None:
        with self._lock:
            metrics = list(self._metrics.values())
        for metric in metrics:
            metric.reset()


METRICS = MetricsRegistry()

HTTP_REQUESTS_TOTAL = METRICS.counter(
    "med_agent_http_requests_total",
    "HTTP 请求数（按路由模板聚合，不含患者 ID）",
    ("method", "route", "status"),
)
HTTP_REQUEST_LATENCY_MS = METRICS.histogram(
    "med_agent_http_request_latency_ms",
    "HTTP 请求耗时（毫秒）",
    ("method", "route"),
)
MEMORY_RECALL_TOTAL = METRICS.counter(
    "med_agent_memory_recall_total",
    "患者记忆召回次数",
    ("backend", "outcome"),
)
MEMORY_RECALL_LATENCY_MS = METRICS.histogram(
    "med_agent_memory_recall_latency_ms",
    "患者记忆召回耗时（毫秒）",
    ("backend",),
)
MEMORY_WRITE_TOTAL = METRICS.counter(
    "med_agent_memory_write_total",
    "患者记忆写入次数",
    ("backend", "outcome"),
)
MEMORY_WRITE_LATENCY_MS = METRICS.histogram(
    "med_agent_memory_write_latency_ms",
    "患者记忆写入耗时（毫秒）",
    ("backend",),
)
MEMORY_CONFLICTS_TOTAL = METRICS.counter(
    "med_agent_memory_conflicts_total",
    "记忆冲突事件数（created / approved / rejected）",
    ("action",),
)
MEMORY_SHADOW_READ_TOTAL = METRICS.counter(
    "med_agent_memory_shadow_read_total",
    "双写影子读比对结果（match / mismatch / error）",
    ("result",),
)
RULE_DISPUTES_TOTAL = METRICS.counter(
    "med_agent_rule_disputes_total",
    "LLM 对规则结论的异议数（按规则类型与裁决结果）",
    ("rule_type", "outcome"),
)
SESSION_EVENTS_TOTAL = METRICS.counter(
    "med_agent_session_events_total",
    "会话事件数（created / waiting_review / completed / rejected / deleted / expired_cleaned）",
    ("event",),
)
SESSION_RESUME_TOTAL = METRICS.counter(
    "med_agent_session_resume_total",
    "复核后会话恢复结果（ok / error）",
    ("outcome",),
)
SESSION_RESUME_LATENCY_MS = METRICS.histogram(
    "med_agent_session_resume_latency_ms",
    "复核后会话恢复耗时（毫秒）",
)


def reset_metrics() -> None:
    """清空所有指标值，供测试隔离使用。"""
    METRICS.reset()
