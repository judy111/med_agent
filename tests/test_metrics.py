"""Prometheus 指标、告警评估与运维接口测试。"""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from med_agent.alerts import evaluate_memory_alerts
from med_agent.api.main import app
from med_agent.config import Settings
from med_agent.metrics import (
    MEMORY_RECALL_LATENCY_MS,
    MEMORY_RECALL_TOTAL,
    Counter,
    Histogram,
    escape_label_value,
    reset_metrics,
)


class _FakeStore:
    shadow_stats = SimpleNamespace(
        snapshot=lambda: {
            "total": 10,
            "matched": 5,
            "mismatched": 5,
            "errors": 0,
            "match_rate": 0.5,
            "field_mismatches": {"diagnoses": 5},
            "last_diff": None,
            "last_at": "2026-12-04T10:00:00+08:00",
        }
    )

    def stats(self, scope_id=None):
        return {
            "items": {"allergy": {"active": 2}},
            "conflicts": {"pending": 3},
            "cases": 4,
            "access_log": 10,
            "cache": {"hits": 7, "misses": 2, "evictions": 0, "entries": 1},
        }


def test_counter_and_histogram_render():
    counter = Counter("test_counter_total", "test", ("kind",))
    counter.inc({"kind": "a"})
    counter.inc({"kind": "a"}, 2)
    counter.inc({"kind": "b"})
    assert counter.total(kind="a") == 3
    text = "\n".join(counter.render())
    assert 'test_counter_total{kind="a"} 3' in text
    assert 'test_counter_total{kind="b"} 1' in text

    histogram = Histogram(
        "test_latency_ms",
        "test",
        ("backend",),
        buckets=(10, 50, 100),
    )
    for value in (5, 20, 80):
        histogram.observe(value, {"backend": "json"})
    assert histogram.percentile(0.5, {"backend": "json"}) == 50
    assert histogram.percentile(0.95, {"backend": "json"}) == 100
    assert histogram.percentile_all(0.95) == 100
    rendered = "\n".join(histogram.render())
    assert 'test_latency_ms_bucket{backend="json",le="+Inf"} 3' in rendered
    assert 'test_latency_ms{backend="json"}_count 3' in rendered


def test_label_escaping():
    assert escape_label_value('a"b\\c\nd') == 'a\\"b\\\\c\\nd'


def test_metrics_endpoint_exports_http_and_memory_stats(monkeypatch):
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: _FakeStore())
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        response = client.get("/api/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert "med_agent_http_requests_total" in body
    assert 'route="/api/health"' in body
    assert 'med_agent_memory_items{category="allergy",status="active"} 2' in body
    assert 'med_agent_memory_conflicts{status="pending"} 3' in body
    assert 'med_agent_memory_cache{field="hits"} 7' in body
    assert 'med_agent_memory_alerts_active{severity="warning"}' in body


def test_memory_alerts_endpoint(monkeypatch):
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: _FakeStore())
    with TestClient(app) as client:
        response = client.get("/api/memory/alerts")
    assert response.status_code == 200
    payload = response.json()
    assert "evaluated_at" in payload
    # 影子读差异率 50%，但默认样本阈值 20 未达到，不应误报。
    assert all(item["name"] != "memory_shadow_mismatch_rate" for item in payload["alerts"])


def test_alert_thresholds_trigger():
    reset_metrics()
    MEMORY_RECALL_TOTAL.inc({"backend": "json", "outcome": "ok"}, 8)
    MEMORY_RECALL_TOTAL.inc({"backend": "json", "outcome": "error"}, 2)
    for _ in range(10):
        MEMORY_RECALL_LATENCY_MS.observe(100, {"backend": "json"})

    settings = Settings(
        _env_file=None,
        memory_alert_min_samples=1,
        memory_alert_error_rate=0.01,
        memory_alert_recall_p95_ms=50,
        memory_alert_shadow_min_samples=1,
        memory_alert_shadow_mismatch_rate=0.01,
        memory_alert_conflict_backlog=1,
    )
    alerts = {item.name for item in evaluate_memory_alerts(_FakeStore(), settings)}
    assert alerts == {
        "memory_recall_error_rate",
        "memory_recall_p95_ms",
        "memory_shadow_mismatch_rate",
        "memory_conflict_backlog",
    }

    disabled = settings.model_copy(update={"memory_alert_enabled": False})
    assert evaluate_memory_alerts(_FakeStore(), disabled) == []
