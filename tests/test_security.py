"""API RBAC：key 解析、启动校验与端点角色矩阵。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from med_agent import security
from med_agent.api.main import app
from med_agent.config import Settings, get_settings
from med_agent.schemas.memory import MemoryConflict

RBAC_KEYS = (
    "viewer-key:viewer:viewer-1,"
    "doctor-key:doctor:doctor-1,"
    "admin-key:admin:admin-1"
)


class _ConflictStore:
    def __init__(self):
        self.calls = []

    def list_conflicts(self, patient_id, *, status="pending"):
        return [
            MemoryConflict(
                conflict_id="c1",
                category="allergy",
                created_at="2026-12-04T10:00:00+08:00",
                summary="既往过敏与本次记录冲突",
                status=status,
            )
        ]

    def resolve_conflict(self, conflict_id, *, decision, actor="doctor"):
        self.calls.append((conflict_id, decision, actor))
        return MemoryConflict(
            conflict_id=conflict_id,
            category="allergy",
            created_at="2026-12-04T10:00:00+08:00",
            summary="既往过敏与本次记录冲突",
            status=decision,
            resolved_by=actor,
            resolved_at="2026-12-04T11:00:00+08:00",
        )

    def stats(self, patient_id=None):
        return {"items": {}, "conflicts": {}, "cases": 0, "access_log": 0}


@pytest.fixture()
def rbac(monkeypatch):
    monkeypatch.setenv("RBAC_ENABLED", "true")
    monkeypatch.setenv("RBAC_API_KEYS", RBAC_KEYS)
    get_settings.cache_clear()
    security.clear_key_cache()
    yield
    get_settings.cache_clear()
    security.clear_key_cache()


def test_parse_api_keys():
    keys = security.parse_api_keys("v:viewer:viewer:1,d:doctor:doctor:2")
    assert keys["v"] == security.Principal(actor="viewer:1", role="viewer")
    assert keys["d"].role == "doctor"

    with pytest.raises(ValueError):
        security.parse_api_keys("bad-entry")
    with pytest.raises(ValueError):
        security.parse_api_keys("k:superuser:actor")
    with pytest.raises(ValueError):
        security.parse_api_keys("k:viewer:actor,k:doctor:other")


def test_validate_rbac_settings_requires_keys():
    with pytest.raises(RuntimeError):
        security.validate_rbac_settings(
            Settings(_env_file=None, rbac_enabled=True, rbac_api_keys="")
        )
    security.validate_rbac_settings(
        Settings(_env_file=None, rbac_enabled=False, rbac_api_keys="")
    )


def test_rbac_endpoint_matrix(rbac, monkeypatch):
    store = _ConflictStore()
    monkeypatch.setattr("med_agent.api.main.get_memory_store", lambda: store)

    with TestClient(app) as client:
        # 健康检查公开。
        assert client.get("/api/health").status_code == 200

        # 未认证 / 错误 key。
        assert client.get("/api/memory/stats").status_code == 401
        assert (
            client.get(
                "/api/memory/stats",
                headers={"X-API-Key": "wrong"},
            ).status_code
            == 401
        )

        # viewer 可读，但不能裁决、不能看运维指标。
        assert (
            client.get(
                "/api/memory/stats",
                headers={"X-API-Key": "viewer-key"},
            ).status_code
            == 200
        )
        viewer_resolve = client.post(
            "/api/memory/conflicts/c1/resolve",
            json={"decision": "approved"},
            headers={"X-API-Key": "viewer-key"},
        )
        assert viewer_resolve.status_code == 403

        # doctor 可裁决；请求体里的 actor 不能伪造审计身份。
        doctor_resolve = client.post(
            "/api/memory/conflicts/c1/resolve",
            json={"decision": "approved", "actor": "spoofed"},
            headers={"X-API-Key": "doctor-key"},
        )
        assert doctor_resolve.status_code == 200
        assert store.calls == [("c1", "approved", "doctor-1")]

        assert (
            client.get(
                "/api/metrics",
                headers={"X-API-Key": "viewer-key"},
            ).status_code
            == 403
        )
        assert (
            client.get(
                "/api/metrics",
                headers={"X-API-Key": "admin-key"},
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/api/memory/alerts",
                headers={"X-API-Key": "admin-key"},
            ).status_code
            == 200
        )
