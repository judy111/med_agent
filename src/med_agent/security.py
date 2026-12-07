"""API 最小 RBAC。

角色层级：viewer < doctor < admin。
- viewer：只读（指南问答、复核队列、记忆冲突/统计）；
- doctor：viewer + 生成病历、复核批准、冲突裁决；
- admin：全部权限，含 Prometheus 指标与告警接口。

默认 ``RBAC_ENABLED=false``，方便本地演示；生产必须开启并配置
``RBAC_API_KEYS``。Key 只放在环境变量/密钥管理系统中，不写入仓库。
"""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, Header, HTTPException

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

Role = Literal["viewer", "doctor", "admin"]
ROLE_RANK: dict[str, int] = {"viewer": 1, "doctor": 2, "admin": 3}


@dataclass(frozen=True)
class Principal:
    actor: str
    role: Role


def parse_api_keys(raw: str) -> dict[str, Principal]:
    """解析 ``key:role:actor,key2:role2:actor2``。

    actor 可包含冒号（如 ``doctor:zhang``），因此只按前两个冒号切分。
    """
    principals: dict[str, Principal] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":", 2)
        if len(parts) != 3:
            raise ValueError(
                "RBAC_API_KEYS 条目格式应为 key:role:actor，"
                f"实际为 {entry!r}"
            )
        key, role, actor = (part.strip() for part in parts)
        if not key or not actor:
            raise ValueError(f"RBAC_API_KEYS 条目缺少 key 或 actor：{entry!r}")
        if role not in ROLE_RANK:
            raise ValueError(
                f"RBAC_API_KEYS 角色必须是 viewer/doctor/admin，实际为 {role!r}"
            )
        if key in principals:
            raise ValueError("RBAC_API_KEYS 存在重复 key，拒绝启动")
        principals[key] = Principal(actor=actor, role=role)  # type: ignore[arg-type]
    return principals


@lru_cache(maxsize=4)
def _cached_api_keys(raw: str) -> dict[str, Principal]:
    return parse_api_keys(raw)


def get_api_keys(settings: Settings | None = None) -> dict[str, Principal]:
    settings = settings or get_settings()
    return _cached_api_keys(settings.rbac_api_keys)


def clear_key_cache() -> None:
    _cached_api_keys.cache_clear()


def validate_rbac_settings(settings: Settings | None = None) -> None:
    """启动时校验：开启 RBAC 却未配置 key 属于配置错误。"""
    settings = settings or get_settings()
    if not settings.rbac_enabled:
        return
    try:
        keys = get_api_keys(settings)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if not keys:
        raise RuntimeError("RBAC_ENABLED=true 但 RBAC_API_KEYS 为空")


def _find_principal(api_key: str, keys: dict[str, Principal]) -> Principal | None:
    # 逐个常量时间比较，避免按 key 哈希查找带来的时序差异。
    provided = api_key.encode("utf-8")
    matched: Principal | None = None
    for candidate, principal in keys.items():
        if secrets.compare_digest(provided, candidate.encode("utf-8")):
            matched = principal
    return matched


def get_principal(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> Principal:
    settings = get_settings()
    if not settings.rbac_enabled:
        return Principal(actor="system", role="admin")
    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="缺少 X-API-Key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    principal = _find_principal(x_api_key, get_api_keys(settings))
    if principal is None:
        raise HTTPException(
            status_code=401,
            detail="无效的 X-API-Key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return principal


PrincipalDep = Annotated[Principal, Depends(get_principal)]


def require_role(minimum: Role):
    """FastAPI 依赖：要求至少具备 ``minimum`` 角色。"""

    def dependency(principal: PrincipalDep) -> Principal:
        if ROLE_RANK[principal.role] < ROLE_RANK[minimum]:
            raise HTTPException(
                status_code=403,
                detail=f"需要 {minimum} 权限，当前角色为 {principal.role}",
            )
        return principal

    return dependency


def actor_for(principal: Principal, default: str = "doctor") -> str:
    """RBAC 开启时使用认证身份；关闭时保留调用方默认 actor。"""
    if get_settings().rbac_enabled:
        return principal.actor
    return default
