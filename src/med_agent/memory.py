"""按患者 scope 隔离的记忆存储。

演示用 JSON 文件，生产可替换为 Redis/Postgres；接口保持 recall / write。
scope_id 只用于文件哈希，不直接拼路径，避免路径穿越。
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Protocol, runtime_checkable

from .config import get_settings
from .metrics import MEMORY_SHADOW_READ_TOTAL
from .schemas.emr import EMRExtraction
from .schemas.memory import MemoryConflict, MemoryWriteResult, PatientMemory

logger = logging.getLogger(__name__)

_PLACEHOLDERS = {"", "无", "没有", "否认", "不详", "未发现", "-", "【待补充】"}


def _clean_values(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        value = (value or "").strip()
        if value in _PLACEHOLDERS:
            continue
        if value not in result:
            result.append(value)
    return result


@runtime_checkable
class MemoryRepository(Protocol):
    """记忆存储合同：JSON / Postgres 实现与测试假实现共用。"""

    def recall(
        self,
        scope_id: str | None,
        *,
        query: str | None = None,
    ) -> PatientMemory: ...

    def recall_views(
        self,
        scope_id: str | None,
        *,
        query: str | None = None,
    ) -> tuple[PatientMemory, PatientMemory]:
        """返回 (全量记忆, prompt 视图)。

        全量记忆给确定性规则校验，保证遗漏检查看到所有 active 条目；
        prompt 视图可以按 query 做相关性截断，只用于组装 LLM 上下文。
        """
        ...

    def write(
        self,
        scope_id: str,
        extraction: EMRExtraction,
        case_id: str | None = None,
        *,
        actor: str = "system",
        source_type: str = "auto_final",
    ) -> MemoryWriteResult: ...

    def write_from_dict(
        self,
        scope_id: str,
        extraction: dict,
        case_id: str | None = None,
        *,
        actor: str = "system",
        source_type: str = "auto_final",
    ) -> MemoryWriteResult: ...


class MemoryStore:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, scope_id: str) -> Path:
        digest = hashlib.sha256(scope_id.encode("utf-8")).hexdigest()[:32]
        return self.base_dir / f"{digest}.json"

    def recall(
        self,
        scope_id: str | None,
        *,
        query: str | None = None,
    ) -> PatientMemory:
        """读取患者完整记忆。

        ``query`` 为后续相关性召回预留；JSON 后端暂不使用。
        """
        del query  # 显式标记预留参数，避免静态检查告警。
        if not scope_id:
            return PatientMemory(scope_id="")
        path = self._path(scope_id)
        if not path.exists():
            return PatientMemory(scope_id=scope_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            memory = PatientMemory.model_validate(data)
            if memory.scope_id != scope_id:
                # 文件哈希碰撞/重命名场景，宁可返回空也不跨患者串数据。
                logger.warning("scope 记忆哈希不匹配，返回空记忆")
                return PatientMemory(scope_id=scope_id)
            return memory
        except Exception as exc:  # noqa: BLE001 - 记忆损坏不应阻断临床流程
            logger.warning("读取患者记忆失败，返回空记忆：%s", exc)
            return PatientMemory(scope_id=scope_id)

    def recall_views(
        self,
        scope_id: str | None,
        *,
        query: str | None = None,
    ) -> tuple[PatientMemory, PatientMemory]:
        # JSON 后端没有条目时间戳，无法做相关性排序；两个视图相同，
        # 由 to_prompt(max_items=...) 负责条数裁剪。
        memory = self.recall(scope_id, query=query)
        return memory, memory

    @staticmethod
    def _clean(values: list[str]) -> list[str]:
        return _clean_values(values)

    def write(
        self,
        scope_id: str,
        extraction: EMRExtraction,
        case_id: str | None = None,
        *,
        actor: str = "system",
        source_type: str = "auto_final",
    ) -> MemoryWriteResult:
        # JSON 后端暂不记录 actor/source_type；字段为 Postgres 事件日志预留。
        del actor, source_type
        if not scope_id:
            return MemoryWriteResult(written=False, message="未提供患者 scope，跳过记忆写入")
        with self._lock:
            memory = self.recall(scope_id)
            additions: dict[str, list[str]] = {}

            new_diagnoses = self._clean(
                [condition.name for condition in extraction.past_history.conditions if condition.present]
            )
            new_allergies = self._clean(extraction.past_history.allergies)
            new_medications = self._clean(
                [medication.name for medication in extraction.past_history.medications]
            )

            for label, current, incoming in (
                ("diagnoses", memory.diagnoses, new_diagnoses),
                ("allergies", memory.allergies, new_allergies),
                ("medications", memory.medications, new_medications),
            ):
                added = [item for item in incoming if item not in current]
                if added:
                    current.extend(added)
                    additions[label] = added

            if not additions and (not case_id or case_id in memory.case_ids):
                return MemoryWriteResult(
                    written=False,
                    scope_id=scope_id,
                    additions={},
                    message="没有新增诊断/过敏/用药，未写入",
                )

            memory.updated_at = datetime.now().astimezone().isoformat(timespec="seconds")
            if case_id and case_id not in memory.case_ids:
                memory.case_ids = [*memory.case_ids[-49:], case_id]
            self._save(memory)
            return MemoryWriteResult(
                written=True,
                scope_id=scope_id,
                additions=additions,
                message="已写入患者 scope 记忆",
            )

    def write_from_dict(
        self,
        scope_id: str,
        extraction: dict,
        case_id: str | None = None,
        *,
        actor: str = "system",
        source_type: str = "auto_final",
    ) -> MemoryWriteResult:
        try:
            parsed = EMRExtraction.model_validate(extraction)
        except Exception as exc:  # noqa: BLE001
            return MemoryWriteResult(
                written=False, scope_id=scope_id, message=f"抽取数据无法解析：{exc}"
            )
        return self.write(
            scope_id,
            parsed,
            case_id,
            actor=actor,
            source_type=source_type,
        )

    def _save(self, memory: PatientMemory) -> None:
        path = self._path(memory.scope_id)
        temp = path.with_suffix(".tmp")
        temp.write_text(
            memory.model_dump_json(indent=2),
            encoding="utf-8",
        )
        temp.replace(path)


class InMemoryMemoryStore(MemoryStore):
    """测试与本地开发用的内存实现，复用 JSON 后端的合并逻辑。"""

    def __init__(self) -> None:
        self._memories: dict[str, PatientMemory] = {}
        # 基类 write() 会在持锁时调用 recall()，这里必须可重入。
        self._lock = threading.RLock()

    def recall(
        self,
        scope_id: str | None,
        *,
        query: str | None = None,
    ) -> PatientMemory:
        del query
        if not scope_id:
            return PatientMemory(scope_id="")
        with self._lock:
            memory = self._memories.get(scope_id)
            if memory is None:
                return PatientMemory(scope_id=scope_id)
            return memory.model_copy(deep=True)

    def _save(self, memory: PatientMemory) -> None:
        self._memories[memory.scope_id] = memory.model_copy(deep=True)


@dataclass
class ShadowReadStats:
    """影子读比对统计；只记录计数，不在健康接口暴露 PHI。"""

    total: int = 0
    matched: int = 0
    mismatched: int = 0
    errors: int = 0
    field_mismatches: dict[str, int] = field(default_factory=dict)
    last_diff: dict | None = None
    last_at: str | None = None

    def _touch(self) -> None:
        self.last_at = datetime.now().astimezone().isoformat(timespec="seconds")

    def record_match(self) -> None:
        self.total += 1
        self.matched += 1
        self._touch()

    def record_mismatch(self, diff: dict) -> None:
        self.total += 1
        self.mismatched += 1
        for key in diff:
            self.field_mismatches[key] = self.field_mismatches.get(key, 0) + 1
        self.last_diff = diff
        self._touch()

    def record_error(self) -> None:
        self.total += 1
        self.errors += 1
        self._touch()

    def snapshot(self) -> dict:
        return {
            "total": self.total,
            "matched": self.matched,
            "mismatched": self.mismatched,
            "errors": self.errors,
            "match_rate": (
                round(self.matched / self.total, 4) if self.total else None
            ),
            "field_mismatches": dict(self.field_mismatches),
            "last_diff": self.last_diff,
            "last_at": self.last_at,
        }


def _memory_diff(primary: PatientMemory, secondary: PatientMemory) -> dict:
    """比较两个后端的召回结果，只返回计数，避免把 PHI 写入日志/指标。"""
    diff: dict[str, dict] = {}
    for name in ("allergies", "diagnoses", "medications"):
        left = set(getattr(primary, name))
        right = set(getattr(secondary, name))
        if left != right:
            diff[name] = {
                "primary_count": len(left),
                "secondary_count": len(right),
                "only_primary": len(left - right),
                "only_secondary": len(right - left),
            }
    left_cases = set(primary.case_ids)
    right_cases = set(secondary.case_ids)
    if left_cases != right_cases:
        diff["case_ids"] = {
            "primary_count": len(left_cases),
            "secondary_count": len(right_cases),
            "only_primary": len(left_cases - right_cases),
            "only_secondary": len(right_cases - left_cases),
        }
    return diff


class DualWriteMemoryStore:
    """迁移期双写：写入主后端和 Postgres，按配置选择读取来源。

    - 默认读 JSON（主后端）；
    - ``read_source="postgres"`` 或租户命中灰度名单时读 Postgres；
    - 影子读始终比对两边，差异只记计数，不阻断临床流程。
    """

    def __init__(
        self,
        primary: MemoryRepository,
        secondary: MemoryRepository,
        *,
        read_source: str = "json",
        shadow_read: bool = True,
        tenant_id: str = "default",
        read_tenants: tuple[str, ...] = (),
    ):
        self.primary = primary
        self.secondary = secondary
        self.read_source = read_source if read_source in {"json", "postgres"} else "json"
        self.shadow_read = shadow_read
        self.tenant_id = tenant_id
        self.read_tenants = frozenset(read_tenants)
        self.shadow_stats = ShadowReadStats()
        self._stats_lock = threading.Lock()

    def _prefer_secondary(self) -> bool:
        if self.read_source == "postgres":
            return True
        return bool(self.tenant_id and self.tenant_id in self.read_tenants)

    def recall(
        self,
        scope_id: str | None,
        *,
        query: str | None = None,
    ) -> PatientMemory:
        prefer_secondary = self._prefer_secondary()
        primary_memory: PatientMemory | None = None
        secondary_memory: PatientMemory | None = None
        primary_error: Exception | None = None
        secondary_error: Exception | None = None

        # 影子比对读取全量记忆，避免 Postgres 的相关性截断造成预期差异；
        # 真正返回时再按 query 做一次相关性召回。
        comparison_query = None if self.shadow_read else query
        try:
            primary_memory = self.primary.recall(scope_id, query=comparison_query)
        except Exception as exc:
            primary_error = exc
            logger.exception("JSON 记忆读取失败")
        try:
            secondary_memory = self.secondary.recall(
                scope_id, query=comparison_query
            )
        except Exception as exc:
            secondary_error = exc
            logger.exception("Postgres 记忆读取失败")

        if self.shadow_read and primary_memory is not None and secondary_memory is not None:
            diff = _memory_diff(primary_memory, secondary_memory)
            with self._stats_lock:
                if diff:
                    self.shadow_stats.record_mismatch(diff)
                else:
                    self.shadow_stats.record_match()
            MEMORY_SHADOW_READ_TOTAL.inc(
                {"result": "mismatch" if diff else "match"}
            )
            if diff:
                logger.warning("记忆影子读差异：%s", ",".join(sorted(diff)))
        elif self.shadow_read and (primary_error or secondary_error):
            with self._stats_lock:
                self.shadow_stats.record_error()
            MEMORY_SHADOW_READ_TOTAL.inc({"result": "error"})

        if prefer_secondary:
            if secondary_memory is not None:
                if query and self.shadow_read:
                    try:
                        return self.secondary.recall(scope_id, query=query)
                    except Exception:
                        logger.exception("Postgres 相关性召回失败，使用全量记忆")
                return secondary_memory
            if primary_memory is not None:
                return primary_memory
        else:
            if primary_memory is not None:
                return primary_memory
            if secondary_memory is not None:
                return secondary_memory

        raise RuntimeError("记忆读取失败：两个后端均不可用") from (
            primary_error or secondary_error
        )

    def recall_views(
        self,
        scope_id: str | None,
        *,
        query: str | None = None,
    ) -> tuple[PatientMemory, PatientMemory]:
        # 全量视图用于规则校验；prompt 视图按 query 走读侧后端的相关性召回。
        full = self.recall(scope_id, query=None)
        prompt = self.recall(scope_id, query=query) if query else full
        return full, prompt

    def write(
        self,
        scope_id: str,
        extraction: EMRExtraction,
        case_id: str | None = None,
        *,
        actor: str = "system",
        source_type: str = "auto_final",
    ) -> MemoryWriteResult:
        result = self.primary.write(
            scope_id,
            extraction,
            case_id,
            actor=actor,
            source_type=source_type,
        )
        try:
            secondary_result = self.secondary.write(
                scope_id,
                extraction,
                case_id,
                actor=actor,
                source_type=source_type,
            )
        except Exception:
            logger.exception("Postgres 双写失败（主流程继续）")
            return result
        if secondary_result.conflicts:
            result = result.model_copy(
                update={
                    "conflicts": [
                        *result.conflicts,
                        *secondary_result.conflicts,
                    ]
                }
            )
        return result

    def write_from_dict(
        self,
        scope_id: str,
        extraction: dict,
        case_id: str | None = None,
        *,
        actor: str = "system",
        source_type: str = "auto_final",
    ) -> MemoryWriteResult:
        result = self.primary.write_from_dict(
            scope_id,
            extraction,
            case_id,
            actor=actor,
            source_type=source_type,
        )
        try:
            secondary_result = self.secondary.write_from_dict(
                scope_id,
                extraction,
                case_id,
                actor=actor,
                source_type=source_type,
            )
        except Exception:
            logger.exception("Postgres 双写失败（主流程继续）")
            return result
        if secondary_result.conflicts:
            result = result.model_copy(
                update={
                    "conflicts": [
                        *result.conflicts,
                        *secondary_result.conflicts,
                    ]
                }
            )
        return result

    def stats(self, scope_id: str | None = None) -> dict:
        for repository in (self.secondary, self.primary):
            method = getattr(repository, "stats", None)
            if method is not None:
                return method(scope_id)
        return {}

    def list_conflicts(
        self,
        scope_id: str,
        *,
        status: str = "pending",
    ) -> list[MemoryConflict]:
        for repository in (self.secondary, self.primary):
            method = getattr(repository, "list_conflicts", None)
            if method is not None:
                return method(scope_id, status=status)
        return []

    def resolve_conflict(
        self,
        conflict_id: str,
        *,
        decision: str,
        actor: str = "doctor",
    ) -> MemoryConflict | None:
        for repository in (self.secondary, self.primary):
            method = getattr(repository, "resolve_conflict", None)
            if method is not None:
                return method(conflict_id, decision=decision, actor=actor)
        raise ValueError("当前记忆后端不支持冲突裁决")

    def close(self) -> None:
        for repository in (self.primary, self.secondary):
            close = getattr(repository, "close", None)
            if close is not None:
                close()


def _build_postgres_store(settings) -> MemoryRepository:
    from .postgres_memory import PostgresMemoryStore

    if not settings.memory_db_url:
        raise ValueError("MEMORY_BACKEND=postgres/dual 需要配置 MEMORY_DB_URL")
    return PostgresMemoryStore(
        settings.memory_db_url,
        settings.memory_tenant_id,
        pool_min_size=settings.memory_pool_min_size,
        pool_max_size=settings.memory_pool_max_size,
        recall_max_items=settings.memory_recall_max_items,
        cache_ttl_seconds=settings.memory_cache_ttl_seconds,
        cache_max_entries=settings.memory_cache_max_entries,
    )


@lru_cache(maxsize=1)
def get_memory_store() -> MemoryRepository:
    """按配置返回记忆后端：json / postgres / dual。"""
    settings = get_settings()
    if settings.memory_backend == "json":
        return MemoryStore(settings.memory_dir)
    if settings.memory_backend == "postgres":
        return _build_postgres_store(settings)
    if settings.memory_backend == "dual":
        read_tenants = tuple(
            item.strip()
            for item in settings.memory_postgres_read_tenants.split(",")
            if item.strip()
        )
        return DualWriteMemoryStore(
            MemoryStore(settings.memory_dir),
            _build_postgres_store(settings),
            read_source=settings.memory_read_source,
            shadow_read=settings.memory_shadow_read,
            tenant_id=settings.memory_tenant_id,
            read_tenants=read_tenants,
        )
    raise ValueError(f"未知 MEMORY_BACKEND：{settings.memory_backend}")
