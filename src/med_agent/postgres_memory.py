"""PostgreSQL 患者记忆后端（Phase 1）。

依赖可选：``uv sync --extra postgres``。
首次使用前执行 ``scripts/sql/001_memory.sql`` 建表。

连接按操作创建，适合迁移期的低频写入；高并发场景应替换为连接池。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime

from .memory import _clean_values
from .schemas.emr import EMRExtraction
from .schemas.memory import MemoryConflict, MemoryWriteResult, PatientMemory
from .validation.numeric import normalize_for_match

logger = logging.getLogger(__name__)

_LABELS = {
    "allergy": "allergies",
    "diagnosis": "diagnoses",
    "medication": "medications",
}

_INSERT_ITEM = """
INSERT INTO memory_item (
    tenant_id, patient_scope, category, identity_key, display_value,
    status, confidence, source_case_id, source_type, source_quote,
    first_seen_at, last_seen_at, valid_from, valid_to, updated_at
) VALUES (
    %s, %s, %s, %s, %s,
    'active', %s, %s, %s, %s,
    %s, %s, %s, %s, %s
)
ON CONFLICT (tenant_id, patient_scope, category, identity_key)
WHERE status <> 'resolved'
DO NOTHING
RETURNING item_id
"""

_INSERT_EVENT = """
INSERT INTO memory_event (
    tenant_id, patient_scope, category, action, identity_key,
    payload, source_case_id, actor
) VALUES (%s, %s, %s, 'add', %s, %s::jsonb, %s, %s)
ON CONFLICT DO NOTHING
"""

_INSERT_CASE = """
INSERT INTO memory_case (tenant_id, patient_scope, case_id, seen_at)
VALUES (%s, %s, %s, %s)
ON CONFLICT DO NOTHING
RETURNING case_id
"""

_INSERT_CONFLICT = """
INSERT INTO memory_conflict (
    tenant_id, patient_scope, item_id, category,
    existing_value, incoming_value, source_case_id, status, summary, created_at
) VALUES (
    %s, %s, %s::uuid, %s,
    %s::jsonb, %s::jsonb, %s, 'pending', %s, now()
)
RETURNING conflict_id::text, created_at
"""

_CONFLICT_COLUMNS = """
conflict_id::text, patient_scope, item_id::text, category,
existing_value, incoming_value, source_case_id, status,
created_at, summary, resolved_by, resolved_at
"""

_INSERT_EVENT_WITH_ACTION = """
INSERT INTO memory_event (
    tenant_id, patient_scope, category, action, identity_key,
    payload, source_case_id, actor
) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s)
ON CONFLICT DO NOTHING
"""

_UPDATE_ITEM_STATUS = """
UPDATE memory_item
SET status = %s,
    valid_to = COALESCE(%s, valid_to),
    last_seen_at = now(),
    updated_at = now(),
    version = version + 1
WHERE tenant_id = %s AND item_id = %s::uuid
RETURNING item_id::text
"""

_INSERT_ACCESS_LOG = """
INSERT INTO memory_access_log (
    tenant_id, patient_scope, actor, action, item_id, purpose
) VALUES (%s, %s, %s, %s, %s::uuid, %s)
"""

_ALLERGY_DENIAL_RE = re.compile(
    r"(?:否认|无|没有|未发现|未).{0,8}过敏|过敏史.{0,4}(?:无|没有|否认)"
)
_STOP_WORDS_RE = re.compile(r"(?:停用|停服|停药|停了|不再服用|已停)")


@dataclass(frozen=True)
class _Candidate:
    category: str
    identity_key: str
    display_value: str
    source_quote: str | None
    first_seen_at: datetime
    last_seen_at: datetime
    valid_from: str | None = None
    valid_to: str | None = None


def _single_value(value: str | None) -> str | None:
    cleaned = _clean_values([value or ""])
    return cleaned[0] if cleaned else None


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone().isoformat(timespec="seconds")


def _parse_timestamp(value: str | None) -> datetime:
    if value:
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed
        except ValueError:
            logger.warning("记忆时间戳无法解析，使用当前时间：%s", value)
    return datetime.now().astimezone()


def _first_quote(evidence) -> str | None:
    return next((item.quote for item in evidence if item.quote), None)


def _is_allergy_denial(text: str | None) -> bool:
    if not text:
        return False
    return bool(_ALLERGY_DENIAL_RE.search(normalize_for_match(text)))


def _collect_quotes(value) -> list[str]:
    """递归收集抽取结果里的所有 evidence.quote。"""
    if isinstance(value, dict):
        quotes: list[str] = []
        for key, item in value.items():
            if key == "quote" and isinstance(item, str) and item.strip():
                quotes.append(item)
            else:
                quotes.extend(_collect_quotes(item))
        return quotes
    if isinstance(value, (list, tuple)):
        quotes = []
        for item in value:
            quotes.extend(_collect_quotes(item))
        return quotes
    return []


def _mentions_stop(text: str, name: str) -> bool:
    if not name or name not in text:
        return False
    for match in re.finditer(re.escape(name), text):
        window = text[max(0, match.start() - 12) : match.end() + 12]
        if _STOP_WORDS_RE.search(window):
            return True
    return False


_CATEGORY_WEIGHT = {"allergy": 1.0, "medication": 1.0, "diagnosis": 0.7}


def _relevance_score(
    value: str,
    last_seen: datetime | None,
    category: str,
    query: str,
    now: datetime,
) -> float:
    """相关性 = 0.45 文本相似 + 0.35 新近度 + 0.20 类别权重。"""
    query_norm = normalize_for_match(query)
    value_norm = normalize_for_match(value)
    if not query_norm or not value_norm:
        similarity = 0.0
    elif value_norm in query_norm:
        similarity = 1.0
    else:
        value_chars = set(value_norm)
        similarity = len(value_chars & set(query_norm)) / max(1, len(value_chars))

    if last_seen is None:
        age_days = 3650.0
    else:
        if last_seen.tzinfo is None:
            last_seen = last_seen.replace(tzinfo=UTC)
        age_days = max(0.0, (now - last_seen).total_seconds() / 86400)
    recency = 0.5 ** (age_days / 180)
    weight = _CATEGORY_WEIGHT.get(category, 0.5)
    return 0.45 * similarity + 0.35 * recency + 0.20 * weight


@dataclass(frozen=True)
class _PendingConflict:
    category: str
    item_id: str
    identity_key: str
    existing_value: dict
    incoming_value: dict
    source_case_id: str | None
    summary: str


class PostgresMemoryStore:
    """基于 memory_event / memory_item / memory_case 的记忆存储。"""

    def __init__(
        self,
        dsn: str,
        tenant_id: str = "default",
        *,
        pool_min_size: int = 1,
        pool_max_size: int = 4,
        recall_max_items: int = 20,
        cache_ttl_seconds: int = 30,
        cache_max_entries: int = 256,
    ):
        if not dsn:
            raise ValueError("PostgresMemoryStore 需要 MEMORY_DB_URL")
        self.dsn = dsn
        self.tenant_id = tenant_id or "default"
        self.pool_min_size = max(1, pool_min_size)
        self.pool_max_size = max(self.pool_min_size, pool_max_size)
        self.recall_max_items = max(1, recall_max_items)
        self.cache_ttl_seconds = max(0, cache_ttl_seconds)
        self.cache_max_entries = max(1, cache_max_entries)
        self._cache: OrderedDict[tuple, tuple[float, int, PatientMemory]] = (
            OrderedDict()
        )
        self._cache_versions: dict[str, int] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_evictions = 0
        self._cache_lock = threading.Lock()
        self._pool = None
        self._pool_lock = threading.Lock()

    def _get_pool(self):
        if self._pool is not None:
            return self._pool
        with self._pool_lock:
            if self._pool is None:
                try:
                    from psycopg_pool import ConnectionPool
                except ImportError as exc:  # pragma: no cover
                    raise RuntimeError(
                        "Postgres 记忆后端需要 psycopg_pool：uv sync --extra postgres"
                    ) from exc
                self._pool = ConnectionPool(
                    self.dsn,
                    min_size=self.pool_min_size,
                    max_size=self.pool_max_size,
                    open=True,
                )
        return self._pool

    @contextmanager
    def _connection(self):
        with self._get_pool().connection() as conn:
            self._set_tenant(conn)
            yield conn

    def _set_tenant(self, conn) -> None:
        # RLS 依赖事务级租户上下文；未设置时查询返回空（fail closed）。
        conn.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (self.tenant_id,),
        )

    def close(self) -> None:
        with self._pool_lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()

    def _cache_key_locked(self, scope_id: str, query: str | None) -> tuple:
        normalized = normalize_for_match(query or "")
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        version = self._cache_versions.get(scope_id, 0)
        # 区分全量视图和相关性视图，避免只有标点的 query 与 None 共用缓存。
        mode = "ranked" if query else "full"
        return (scope_id, mode, digest, self.recall_max_items, version)

    def _cache_get(self, scope_id: str, query: str | None) -> PatientMemory | None:
        if self.cache_ttl_seconds <= 0:
            return None
        with self._cache_lock:
            key = self._cache_key_locked(scope_id, query)
            entry = self._cache.get(key)
            if entry is None:
                self._cache_misses += 1
                return None
            expires_at, version, memory = entry
            current_version = self._cache_versions.get(scope_id, 0)
            if expires_at <= time.monotonic() or version != current_version:
                self._cache.pop(key, None)
                self._cache_misses += 1
                return None
            self._cache.move_to_end(key)
            self._cache_hits += 1
            return memory.model_copy(deep=True)

    def _cache_set(
        self,
        scope_id: str,
        query: str | None,
        memory: PatientMemory,
    ) -> None:
        if self.cache_ttl_seconds <= 0:
            return
        with self._cache_lock:
            key = self._cache_key_locked(scope_id, query)
            version = self._cache_versions.get(scope_id, 0)
            self._cache[key] = (
                time.monotonic() + self.cache_ttl_seconds,
                version,
                memory.model_copy(deep=True),
            )
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_max_entries:
                self._cache.popitem(last=False)
                self._cache_evictions += 1

    def _invalidate_cache(self, scope_id: str) -> None:
        with self._cache_lock:
            self._cache_versions[scope_id] = (
                self._cache_versions.get(scope_id, 0) + 1
            )
            stale = [key for key in self._cache if key[0] == scope_id]
            for key in stale:
                del self._cache[key]

    def cache_stats(self) -> dict:
        with self._cache_lock:
            return {
                "enabled": self.cache_ttl_seconds > 0,
                "ttl_seconds": self.cache_ttl_seconds,
                "entries": len(self._cache),
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "evictions": self._cache_evictions,
            }

    def _load_recall_rows(self, scope_id: str):
        """一次召回只读一次库、记一条访问审计。"""
        with self._connection() as conn:
            self._set_tenant(conn)
            rows = conn.execute(
                """
                SELECT category, display_value, last_seen_at, updated_at
                FROM memory_item
                WHERE tenant_id = %s
                  AND patient_scope = %s
                  AND status = 'active'
                ORDER BY first_seen_at ASC, item_id ASC
                """,
                (self.tenant_id, scope_id),
            ).fetchall()
            case_rows = conn.execute(
                """
                SELECT case_id, seen_at FROM (
                    SELECT case_id, seen_at
                    FROM memory_case
                    WHERE tenant_id = %s AND patient_scope = %s
                    ORDER BY seen_at DESC
                    LIMIT 50
                ) recent
                ORDER BY seen_at ASC
                """,
                (self.tenant_id, scope_id),
            ).fetchall()
            conflict_rows = conn.execute(
                f"""
                SELECT {_CONFLICT_COLUMNS}
                FROM memory_conflict
                WHERE tenant_id = %s
                  AND patient_scope = %s
                  AND status = 'pending'
                ORDER BY created_at ASC
                """,
                (self.tenant_id, scope_id),
            ).fetchall()
            self._log_access(
                conn,
                scope_id,
                "system",
                "recall",
                purpose="prompt",
            )
        conflicts = [self._conflict_from_row(row) for row in conflict_rows]
        return rows, case_rows, conflicts

    def _build_memory(
        self,
        scope_id: str,
        rows,
        case_rows,
        conflicts: list[MemoryConflict],
        *,
        query: str | None,
    ) -> PatientMemory:
        buckets: dict[str, list[str]] = {
            "allergy": [],
            "diagnosis": [],
            "medication": [],
        }
        if query and rows:
            now = datetime.now().astimezone()
            scored: dict[str, list[tuple[float, int, str]]] = {
                key: [] for key in buckets
            }
            for index, (category, value, last_seen_at, _updated_at) in enumerate(rows):
                if category not in scored:
                    continue
                score = _relevance_score(value, last_seen_at, category, query, now)
                scored[category].append((score, index, value))
            for category, items in scored.items():
                if category == "allergy":
                    # 过敏是硬约束：全量保留，不按相关性截断。
                    items.sort(key=lambda item: item[1])
                    buckets[category] = [value for _, _, value in items]
                else:
                    items.sort(key=lambda item: item[0])
                    buckets[category] = [
                        value for _, _, value in items[-self.recall_max_items :]
                    ]
        else:
            for category, value, _last_seen_at, _updated_at in rows:
                if category in buckets:
                    buckets[category].append(value)

        latest: datetime | None = None
        for _category, _value, _last_seen_at, updated_at in rows:
            if updated_at and (latest is None or updated_at > latest):
                latest = updated_at

        for _, seen_at in case_rows:
            if seen_at and (latest is None or seen_at > latest):
                latest = seen_at

        return PatientMemory(
            scope_id=scope_id,
            allergies=buckets["allergy"],
            diagnoses=buckets["diagnosis"],
            medications=buckets["medication"],
            conflicts=conflicts,
            updated_at=_iso(latest),
            case_ids=[case_id for case_id, _ in case_rows],
        )

    def recall(
        self,
        scope_id: str | None,
        *,
        query: str | None = None,
    ) -> PatientMemory:
        if not scope_id:
            return PatientMemory(scope_id="")

        cached = self._cache_get(scope_id, query)
        if cached is not None:
            with self._connection() as conn:
                self._log_access(
                    conn,
                    scope_id,
                    "system",
                    "recall",
                    purpose="cache_hit",
                )
            return cached

        rows, case_rows, conflicts = self._load_recall_rows(scope_id)
        memory = self._build_memory(
            scope_id,
            rows,
            case_rows,
            conflicts,
            query=query,
        )
        self._cache_set(scope_id, query, memory)
        return memory

    def recall_views(
        self,
        scope_id: str | None,
        *,
        query: str | None = None,
    ) -> tuple[PatientMemory, PatientMemory]:
        """返回 (全量记忆, prompt 视图)。

        全量视图不做相关性截断，供规则校验做完整遗漏检查；prompt 视图
        按 query 排序截断，只用于组装 LLM 上下文。两边共享一次数据库读取。
        """
        if not scope_id:
            empty = PatientMemory(scope_id="")
            return empty, empty

        full = self._cache_get(scope_id, None)
        prompt = self._cache_get(scope_id, query) if query else full
        if full is not None and prompt is not None:
            with self._connection() as conn:
                self._log_access(
                    conn,
                    scope_id,
                    "system",
                    "recall",
                    purpose="cache_hit",
                )
            return full, prompt

        rows, case_rows, conflicts = self._load_recall_rows(scope_id)
        if full is None:
            full = self._build_memory(
                scope_id,
                rows,
                case_rows,
                conflicts,
                query=None,
            )
            self._cache_set(scope_id, None, full)
        if query:
            if prompt is None:
                prompt = self._build_memory(
                    scope_id,
                    rows,
                    case_rows,
                    conflicts,
                    query=query,
                )
                self._cache_set(scope_id, query, prompt)
        else:
            prompt = full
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
        if not scope_id:
            return MemoryWriteResult(written=False, message="未提供患者 scope，跳过记忆写入")

        now = datetime.now().astimezone()
        candidates = list(self._candidates(extraction, now=now))

        with self._connection() as conn:
            self._set_tenant(conn)
            existing = self._load_active_items(conn, scope_id)
            pending = self._detect_conflicts(extraction, existing, case_id=case_id)
            stored_conflicts = self._insert_conflicts(conn, scope_id, pending)
            additions = self._insert_candidates(
                conn,
                scope_id,
                candidates,
                case_id=case_id,
                actor=actor,
                source_type=source_type,
            )
            case_new = (
                self._record_case(conn, scope_id, case_id, now) if case_id else False
            )
            self._log_access(conn, scope_id, actor, "write", purpose=source_type)

        if not additions and not case_new and not stored_conflicts:
            return MemoryWriteResult(
                written=False,
                scope_id=scope_id,
                additions={},
                message="没有新增诊断/过敏/用药，未写入",
            )
        self._invalidate_cache(scope_id)
        message = "已写入患者 scope 记忆"
        if stored_conflicts:
            message += f"；检测到 {len(stored_conflicts)} 条待裁决冲突"
        return MemoryWriteResult(
            written=True,
            scope_id=scope_id,
            additions=additions,
            conflicts=stored_conflicts,
            message=message,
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
                written=False,
                scope_id=scope_id,
                message=f"抽取数据无法解析：{exc}",
            )
        return self.write(
            scope_id,
            parsed,
            case_id,
            actor=actor,
            source_type=source_type,
        )

    def import_legacy(self, scope_id: str, memory: PatientMemory) -> dict[str, int]:
        """把 JSON 旧数据导入 Postgres，可重复执行。"""
        if not scope_id:
            return {"items": 0, "cases": 0}

        seen = _parse_timestamp(memory.updated_at)
        candidates = [
            *self._legacy_candidates(memory.allergies, "allergy", seen),
            *self._legacy_candidates(memory.diagnoses, "diagnosis", seen),
            *self._legacy_candidates(memory.medications, "medication", seen),
        ]

        with self._connection() as conn:
            self._set_tenant(conn)
            additions = self._insert_candidates(
                conn,
                scope_id,
                candidates,
                case_id=None,
                actor="migration",
                source_type="legacy",
            )
            cases = sum(
                1
                for case_id in memory.case_ids[-50:]
                if self._record_case(conn, scope_id, case_id, seen)
            )

        items = sum(len(values) for values in additions.values())
        if items or cases:
            self._invalidate_cache(scope_id)
        return {
            "items": items,
            "cases": cases,
        }

    def stats(self, scope_id: str | None = None) -> dict:
        """记忆数量统计，供健康检查/运维面板使用（不含具体 PHI）。"""
        where = "tenant_id = %s"
        params: list = [self.tenant_id]
        if scope_id:
            where += " AND patient_scope = %s"
            params.append(scope_id)

        with self._connection() as conn:
            self._set_tenant(conn)
            item_rows = conn.execute(
                f"""
                SELECT category, status, count(*)
                FROM memory_item
                WHERE {where}
                GROUP BY category, status
                """,
                params,
            ).fetchall()
            conflict_rows = conn.execute(
                f"""
                SELECT status, count(*)
                FROM memory_conflict
                WHERE {where}
                GROUP BY status
                """,
                params,
            ).fetchall()
            case_count = conn.execute(
                f"SELECT count(*) FROM memory_case WHERE {where}",
                params,
            ).fetchone()[0]
            access_count = conn.execute(
                f"SELECT count(*) FROM memory_access_log WHERE {where}",
                params,
            ).fetchone()[0]

        items: dict[str, dict[str, int]] = {}
        for category, status, count in item_rows:
            items.setdefault(category, {})[status] = int(count)
        conflicts = {status: int(count) for status, count in conflict_rows}
        return {
            "tenant_id": self.tenant_id,
            "scope_id": scope_id,
            "items": items,
            "conflicts": conflicts,
            "cases": int(case_count),
            "access_log": int(access_count),
            "cache": self.cache_stats(),
        }

    def list_conflicts(
        self,
        scope_id: str,
        *,
        status: str = "pending",
    ) -> list[MemoryConflict]:
        if not scope_id:
            return []
        with self._connection() as conn:
            self._set_tenant(conn)
            rows = conn.execute(
                f"""
                SELECT {_CONFLICT_COLUMNS}
                FROM memory_conflict
                WHERE tenant_id = %s AND patient_scope = %s AND status = %s
                ORDER BY created_at ASC
                """,
                (self.tenant_id, scope_id, status),
            ).fetchall()
        return [self._conflict_from_row(row) for row in rows]

    def resolve_conflict(
        self,
        conflict_id: str,
        *,
        decision: str,
        actor: str = "doctor",
    ) -> MemoryConflict | None:
        if decision not in {"approved", "rejected"}:
            raise ValueError("decision 只能是 approved 或 rejected")

        with self._connection() as conn:
            self._set_tenant(conn)
            row = conn.execute(
                f"""
                SELECT {_CONFLICT_COLUMNS}
                FROM memory_conflict
                WHERE tenant_id = %s AND conflict_id = %s::uuid
                FOR UPDATE
                """,
                (self.tenant_id, conflict_id),
            ).fetchone()
            if row is None:
                return None

            current = self._conflict_from_row(row)
            if current.status != "pending":
                return current

            scope_id = row[1]
            if decision == "approved" and current.item_id:
                action = str(current.incoming_value.get("action", ""))
                target_status = "resolved" if action == "stop_medication" else "negated"
                valid_to = date.today() if action == "stop_medication" else None
                conn.execute(
                    _UPDATE_ITEM_STATUS,
                    (
                        target_status,
                        valid_to,
                        self.tenant_id,
                        current.item_id,
                    ),
                )

            event_action = "resolve" if decision == "approved" else "reject"
            payload = json.dumps(
                {"decision": decision, "conflict_id": conflict_id},
                ensure_ascii=False,
            )
            conn.execute(
                _INSERT_EVENT_WITH_ACTION,
                (
                    self.tenant_id,
                    scope_id,
                    current.category,
                    event_action,
                    str(current.existing_value.get("identity_key", "")),
                    payload,
                    current.source_case_id,
                    actor,
                ),
            )
            conn.execute(
                """
                UPDATE memory_conflict
                SET status = %s, resolved_by = %s, resolved_at = now()
                WHERE tenant_id = %s AND conflict_id = %s::uuid
                """,
                (decision, actor, self.tenant_id, conflict_id),
            )
            self._log_access(
                conn,
                scope_id,
                actor,
                "resolve_conflict",
                item_id=current.item_id,
                purpose=decision,
            )
            updated = conn.execute(
                f"""
                SELECT {_CONFLICT_COLUMNS}
                FROM memory_conflict
                WHERE tenant_id = %s AND conflict_id = %s::uuid
                """,
                (self.tenant_id, conflict_id),
            ).fetchone()

        if updated is not None:
            self._invalidate_cache(scope_id)
        return self._conflict_from_row(updated) if updated else None

    def _load_active_items(
        self,
        conn,
        scope_id: str,
    ) -> dict[tuple[str, str], dict]:
        rows = conn.execute(
            """
            SELECT item_id::text, category, identity_key, display_value
            FROM memory_item
            WHERE tenant_id = %s AND patient_scope = %s AND status = 'active'
            FOR UPDATE
            """,
            (self.tenant_id, scope_id),
        ).fetchall()
        return {
            (category, identity): {
                "item_id": item_id,
                "category": category,
                "identity_key": identity,
                "display_value": display,
            }
            for item_id, category, identity, display in rows
        }

    def _detect_conflicts(
        self,
        extraction: EMRExtraction,
        existing: dict[tuple[str, str], dict],
        *,
        case_id: str | None,
    ) -> list[_PendingConflict]:
        past = extraction.past_history
        conflicts: list[_PendingConflict] = []
        seen: set[tuple[str, str, str]] = set()

        for condition in past.conditions:
            if condition.present:
                continue
            value = _single_value(condition.name)
            if not value:
                continue
            identity = normalize_for_match(value)
            item = existing.get(("diagnosis", identity))
            key = ("diagnosis", identity, "deny_diagnosis")
            if item is None or key in seen:
                continue
            seen.add(key)
            quote = _first_quote(condition.evidence) or _first_quote(past.evidence)
            conflicts.append(
                _PendingConflict(
                    category="diagnosis",
                    item_id=item["item_id"],
                    identity_key=identity,
                    existing_value={
                        "item_id": item["item_id"],
                        "identity_key": identity,
                        "display_value": item["display_value"],
                    },
                    incoming_value={
                        "action": "deny_diagnosis",
                        "display_value": value,
                        "present": False,
                        "source_case_id": case_id,
                        "source_quote": quote,
                    },
                    source_case_id=case_id,
                    summary=(
                        f"既往诊断“{item['display_value']}”，"
                        f"本次对话否认“{value}”，需医生裁决。"
                    ),
                )
            )

        notes = past.allergy_notes or ""
        if _is_allergy_denial(notes) and not _clean_values(past.allergies):
            quote = _first_quote(past.evidence)
            for (category, identity), item in existing.items():
                if category != "allergy":
                    continue
                key = ("allergy", identity, "deny_allergies")
                if key in seen:
                    continue
                seen.add(key)
                conflicts.append(
                    _PendingConflict(
                        category="allergy",
                        item_id=item["item_id"],
                        identity_key=identity,
                        existing_value={
                            "item_id": item["item_id"],
                            "identity_key": identity,
                            "display_value": item["display_value"],
                        },
                        incoming_value={
                            "action": "deny_allergies",
                            "notes": notes,
                            "source_case_id": case_id,
                            "source_quote": quote,
                        },
                        source_case_id=case_id,
                        summary=(
                            f"既往过敏“{item['display_value']}”，"
                            f"本次记录“{notes}”，需医生裁决。"
                        ),
                    )
                )

        quotes = _collect_quotes(extraction.model_dump(mode="json"))
        for (category, identity), item in existing.items():
            if category != "medication":
                continue
            quote = next(
                (
                    text
                    for text in quotes
                    if _mentions_stop(text, item["display_value"])
                ),
                None,
            )
            key = ("medication", identity, "stop_medication")
            if quote is None or key in seen:
                continue
            seen.add(key)
            conflicts.append(
                _PendingConflict(
                    category="medication",
                    item_id=item["item_id"],
                    identity_key=identity,
                    existing_value={
                        "item_id": item["item_id"],
                        "identity_key": identity,
                        "display_value": item["display_value"],
                    },
                    incoming_value={
                        "action": "stop_medication",
                        "display_value": item["display_value"],
                        "source_case_id": case_id,
                        "source_quote": quote,
                    },
                    source_case_id=case_id,
                    summary=(
                        f"既往用药“{item['display_value']}”，"
                        f"本次记录提示停药，需医生裁决。"
                    ),
                )
            )

        return conflicts

    def _insert_conflicts(
        self,
        conn,
        scope_id: str,
        conflicts: list[_PendingConflict],
    ) -> list[MemoryConflict]:
        stored: list[MemoryConflict] = []
        for conflict in conflicts:
            if self._pending_conflict_exists(conn, scope_id, conflict):
                continue
            row = conn.execute(
                _INSERT_CONFLICT,
                (
                    self.tenant_id,
                    scope_id,
                    conflict.item_id,
                    conflict.category,
                    json.dumps(conflict.existing_value, ensure_ascii=False),
                    json.dumps(conflict.incoming_value, ensure_ascii=False),
                    conflict.source_case_id,
                    conflict.summary,
                ),
            ).fetchone()
            if row is None:
                continue
            stored.append(
                MemoryConflict(
                    conflict_id=row[0],
                    item_id=conflict.item_id,
                    category=conflict.category,
                    existing_value=conflict.existing_value,
                    incoming_value=conflict.incoming_value,
                    source_case_id=conflict.source_case_id,
                    status="pending",
                    created_at=_iso(row[1]) or "",
                    summary=conflict.summary,
                )
            )
        return stored

    def _pending_conflict_exists(
        self,
        conn,
        scope_id: str,
        conflict: _PendingConflict,
    ) -> bool:
        row = conn.execute(
            """
            SELECT 1
            FROM memory_conflict
            WHERE tenant_id = %s
              AND patient_scope = %s
              AND category = %s
              AND item_id IS NOT DISTINCT FROM %s::uuid
              AND source_case_id IS NOT DISTINCT FROM %s
              AND status = 'pending'
            LIMIT 1
            """,
            (
                self.tenant_id,
                scope_id,
                conflict.category,
                conflict.item_id,
                conflict.source_case_id,
            ),
        ).fetchone()
        return row is not None

    @staticmethod
    def _conflict_from_row(row) -> MemoryConflict:
        (
            conflict_id,
            _patient_scope,
            item_id,
            category,
            existing_value,
            incoming_value,
            source_case_id,
            status,
            created_at,
            summary,
            resolved_by,
            resolved_at,
        ) = row
        return MemoryConflict(
            conflict_id=conflict_id,
            item_id=item_id,
            category=category,
            existing_value=existing_value or {},
            incoming_value=incoming_value or {},
            source_case_id=source_case_id,
            status=status,
            created_at=_iso(created_at) or "",
            summary=summary or "",
            resolved_by=resolved_by,
            resolved_at=_iso(resolved_at),
        )

    def _log_access(
        self,
        conn,
        scope_id: str,
        actor: str,
        action: str,
        *,
        item_id: str | None = None,
        purpose: str | None = None,
    ) -> None:
        conn.execute(
            _INSERT_ACCESS_LOG,
            (self.tenant_id, scope_id, actor, action, item_id, purpose),
        )

    def _candidates(
        self,
        extraction: EMRExtraction,
        *,
        now: datetime,
    ):
        past = extraction.past_history
        section_quote = _first_quote(past.evidence)

        for value in _clean_values(past.allergies):
            identity = normalize_for_match(value)
            if identity:
                yield _Candidate("allergy", identity, value, section_quote, now, now)

        for condition in past.conditions:
            if not condition.present:
                continue
            value = _single_value(condition.name)
            if not value:
                continue
            identity = normalize_for_match(value)
            if identity:
                yield _Candidate(
                    "diagnosis",
                    identity,
                    value,
                    _first_quote(condition.evidence),
                    now,
                    now,
                )

        for medication in past.medications:
            value = _single_value(medication.name)
            if not value:
                continue
            identity = normalize_for_match(value)
            if identity:
                yield _Candidate(
                    "medication",
                    identity,
                    value,
                    _first_quote(medication.evidence),
                    now,
                    now,
                )

    @staticmethod
    def _legacy_candidates(values: list[str], category: str, seen: datetime):
        for value in _clean_values(values):
            identity = normalize_for_match(value)
            if identity:
                yield _Candidate(category, identity, value, None, seen, seen)

    def _insert_candidates(
        self,
        conn,
        scope_id: str,
        candidates: list[_Candidate],
        *,
        case_id: str | None,
        actor: str,
        source_type: str,
    ) -> dict[str, list[str]]:
        additions: dict[str, list[str]] = {}
        for candidate in candidates:
            row = conn.execute(
                _INSERT_ITEM,
                (
                    self.tenant_id,
                    scope_id,
                    candidate.category,
                    candidate.identity_key,
                    candidate.display_value,
                    None,  # confidence 在 Phase 3 按字段路径映射
                    case_id,
                    source_type,
                    candidate.source_quote,
                    candidate.first_seen_at,
                    candidate.last_seen_at,
                    candidate.valid_from,
                    candidate.valid_to,
                    candidate.last_seen_at,
                ),
            ).fetchone()
            if row is None:
                continue

            additions.setdefault(_LABELS[candidate.category], []).append(
                candidate.display_value
            )
            payload = json.dumps(
                {
                    "value": candidate.display_value,
                    "status": "active",
                    "source_type": source_type,
                },
                ensure_ascii=False,
            )
            conn.execute(
                _INSERT_EVENT,
                (
                    self.tenant_id,
                    scope_id,
                    candidate.category,
                    candidate.identity_key,
                    payload,
                    case_id,
                    actor,
                ),
            )
        return additions

    def _record_case(
        self,
        conn,
        scope_id: str,
        case_id: str,
        seen_at: datetime,
    ) -> bool:
        row = conn.execute(
            _INSERT_CASE,
            (self.tenant_id, scope_id, case_id, seen_at),
        ).fetchone()
        return row is not None
