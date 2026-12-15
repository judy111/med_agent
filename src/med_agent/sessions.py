"""会话管理：示例/演示用 JSON 存储与生产用 PostgreSQL 存储。

会话元数据与消息缓冲由本模块管理；LangGraph 流程状态由 checkpointer 管理
（``thread_id = session_id``）。会话内容属于短期过程态，不能自动写入患者
长期记忆。
"""

from __future__ import annotations

import json
import logging
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from .config import Settings, get_settings
from .metrics import SESSION_EVENTS_TOTAL
from .schemas.session import (
    MessageRole,
    Session,
    SessionKind,
    SessionMessage,
    SessionStatus,
)

logger = logging.getLogger(__name__)

_ALLOWED_UPDATE_FIELDS = {
    "title",
    "status",
    "review_item_id",
    "expires_at",
    "deleted_at",
}


class SessionConflict(RuntimeError):
    """乐观锁版本冲突，或会话当前状态不允许该操作。"""


class SessionNotFound(RuntimeError):
    """会话不存在或已删除。"""


def _now() -> datetime:
    return datetime.now().astimezone()


def _iso(value: datetime) -> str:
    return value.astimezone().isoformat(timespec="seconds")


def _parse_dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=_now().tzinfo)
    return parsed


class SessionRepository(Protocol):
    def create(
        self,
        *,
        session_id: str,
        tenant_id: str,
        patient_id: str | None,
        kind: SessionKind,
        owner: str,
        title: str | None,
        case_id: str,
        expires_at: str,
    ) -> Session: ...

    def get(self, session_id: str, *, include_deleted: bool = False) -> Session | None: ...

    def get_by_case_id(self, case_id: str) -> Session | None: ...

    def get_by_review_item(self, review_item_id: str) -> Session | None: ...

    def list(
        self,
        *,
        tenant_id: str = "default",
        patient_id: str | None = None,
        status: str | None = None,
        owner: str | None = None,
        limit: int = 50,
        include_expired: bool = False,
        include_deleted: bool = False,
    ) -> list[Session]: ...

    def update(
        self,
        session_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> Session: ...

    def append_message(
        self,
        *,
        session_id: str,
        role: MessageRole,
        content: dict[str, Any],
        state_ref: dict[str, Any] | None = None,
    ) -> SessionMessage: ...

    def list_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[SessionMessage]: ...

    def delete(self, session_id: str) -> bool: ...

    def expire_stale(self, now: datetime) -> int: ...

    def purge_expired(self, now: datetime) -> list[str]: ...

    def stats(self) -> dict[str, Any]: ...


class JsonSessionStore:
    """单文件 JSON 会话存储（演示/测试）。``path=None`` 时为纯内存实现。"""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.RLock()
        self._sessions: dict[str, Session] = {}
        self._messages: dict[str, list[SessionMessage]] = {}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                self._load()
            else:
                self._save_locked()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._sessions = {
                item["session_id"]: Session.model_validate(item)
                for item in raw.get("sessions", [])
            }
            self._messages = {
                key: [SessionMessage.model_validate(item) for item in value]
                for key, value in (raw.get("messages") or {}).items()
            }
        except Exception:  # noqa: BLE001 - 文件损坏时退回空状态，避免阻断流程
            logger.warning("会话文件损坏，已重置为空")
            self._sessions = {}
            self._messages = {}

    def _save_locked(self) -> None:
        if self.path is None:
            return
        payload = {
            "sessions": [
                session.model_dump(mode="json")
                for session in sorted(
                    self._sessions.values(), key=lambda item: item.created_at
                )
            ],
            "messages": {
                session_id: [message.model_dump(mode="json") for message in messages]
                for session_id, messages in self._messages.items()
            },
        }
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp.replace(self.path)

    def create(
        self,
        *,
        session_id: str,
        tenant_id: str,
        patient_id: str | None,
        kind: SessionKind,
        owner: str,
        title: str | None,
        case_id: str,
        expires_at: str,
    ) -> Session:
        now = _iso(_now())
        session = Session(
            session_id=session_id,
            tenant_id=tenant_id,
            patient_id=patient_id,
            kind=kind,
            owner=owner,
            title=title,
            status="active",
            case_id=case_id,
            expires_at=expires_at,
            created_at=now,
            updated_at=now,
            version=1,
        )
        with self._lock:
            self._sessions[session_id] = session
            self._messages[session_id] = []
            self._save_locked()
            return session.model_copy(deep=True)

    def get(self, session_id: str, *, include_deleted: bool = False) -> Session | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if session.deleted_at is not None and not include_deleted:
                return None
            return session.model_copy(deep=True)

    def get_by_case_id(self, case_id: str) -> Session | None:
        with self._lock:
            matches = [
                item
                for item in self._sessions.values()
                if item.case_id == case_id and item.deleted_at is None
            ]
            if not matches:
                return None
            matches.sort(key=lambda item: item.created_at, reverse=True)
            return matches[0].model_copy(deep=True)

    def get_by_review_item(self, review_item_id: str) -> Session | None:
        with self._lock:
            matches = [
                item
                for item in self._sessions.values()
                if item.review_item_id == review_item_id and item.deleted_at is None
            ]
            if not matches:
                return None
            matches.sort(key=lambda item: item.created_at, reverse=True)
            return matches[0].model_copy(deep=True)

    def list(
        self,
        *,
        tenant_id: str = "default",
        patient_id: str | None = None,
        status: str | None = None,
        owner: str | None = None,
        limit: int = 50,
        include_expired: bool = False,
        include_deleted: bool = False,
    ) -> list[Session]:
        with self._lock:
            items = list(self._sessions.values())
        result = []
        for item in items:
            if item.tenant_id != tenant_id:
                continue
            if item.deleted_at is not None and not include_deleted:
                continue
            if patient_id is not None and item.patient_id != patient_id:
                continue
            if status is not None:
                if item.status != status:
                    continue
            elif not include_expired and item.status == "expired":
                continue
            if owner is not None and item.owner != owner:
                continue
            result.append(item.model_copy(deep=True))
        result.sort(key=lambda item: item.created_at, reverse=True)
        return result[: max(1, limit)]

    def update(
        self,
        session_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> Session:
        unknown = set(fields) - _ALLOWED_UPDATE_FIELDS
        if unknown:
            raise ValueError(f"不允许更新的会话字段：{sorted(unknown)}")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.deleted_at is not None:
                raise SessionNotFound("会话不存在")
            if expected_version is not None and session.version != expected_version:
                raise SessionConflict("会话版本冲突，请刷新后重试")
            data = session.model_dump(mode="json")
            data.update(fields)
            data["updated_at"] = _iso(_now())
            data["version"] = session.version + 1
            updated = Session.model_validate(data)
            self._sessions[session_id] = updated
            self._save_locked()
            return updated.model_copy(deep=True)

    def append_message(
        self,
        *,
        session_id: str,
        role: MessageRole,
        content: dict[str, Any],
        state_ref: dict[str, Any] | None = None,
    ) -> SessionMessage:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.deleted_at is not None:
                raise SessionNotFound("会话不存在")
            messages = self._messages.setdefault(session_id, [])
            turn_index = (messages[-1].turn_index if messages else 0) + 1
            message = SessionMessage(
                message_id=uuid4().hex,
                session_id=session_id,
                turn_index=turn_index,
                role=role,
                content=content,
                state_ref=state_ref,
                created_at=_iso(_now()),
            )
            messages.append(message)
            data = session.model_dump(mode="json")
            data["updated_at"] = message.created_at
            self._sessions[session_id] = Session.model_validate(data)
            self._save_locked()
            return message.model_copy(deep=True)

    def list_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[SessionMessage]:
        with self._lock:
            messages = [
                item.model_copy(deep=True)
                for item in self._messages.get(session_id, [])
            ]
        if limit is not None and limit > 0:
            return messages[-limit:]
        return messages

    def delete(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.deleted_at is not None:
                return False
            now = _iso(_now())
            data = session.model_dump(mode="json")
            data["deleted_at"] = now
            data["updated_at"] = now
            data["version"] = session.version + 1
            self._sessions[session_id] = Session.model_validate(data)
            self._save_locked()
            return True

    def expire_stale(self, now: datetime) -> int:
        changed = 0
        with self._lock:
            for session_id, session in list(self._sessions.items()):
                if session.deleted_at is not None:
                    continue
                if session.status not in {"active", "waiting_review"}:
                    continue
                if _parse_dt(session.expires_at) > now:
                    continue
                data = session.model_dump(mode="json")
                data["status"] = "expired"
                data["updated_at"] = _iso(now)
                data["version"] = session.version + 1
                self._sessions[session_id] = Session.model_validate(data)
                changed += 1
            if changed:
                self._save_locked()
        return changed

    def purge_expired(self, now: datetime) -> list[str]:
        self.expire_stale(now)
        purged: list[str] = []
        with self._lock:
            for session_id, session in self._sessions.items():
                if session.deleted_at is None and session.status != "expired":
                    continue
                if self._messages.get(session_id):
                    self._messages[session_id] = []
                    purged.append(session_id)
            if purged:
                self._save_locked()
        return purged

    def stats(self) -> dict[str, Any]:
        with self._lock:
            by_status: dict[str, int] = {}
            for session in self._sessions.values():
                if session.deleted_at is not None:
                    continue
                by_status[session.status] = by_status.get(session.status, 0) + 1
            messages = sum(len(items) for items in self._messages.values())
        return {
            "sessions": sum(by_status.values()),
            "by_status": by_status,
            "messages": messages,
        }


class InMemorySessionStore(JsonSessionStore):
    """纯内存会话存储（测试/无文件系统场景）。"""

    def __init__(self) -> None:
        super().__init__(None)


# ---------------------------------------------------------------------------
# PostgreSQL 实现
# ---------------------------------------------------------------------------

_SESSION_COLUMNS = (
    "session_id, tenant_id, patient_id, kind, owner, title, status, case_id, "
    "review_item_id, version, created_at, updated_at, expires_at, deleted_at"
)
_MESSAGE_COLUMNS = (
    "message_id, session_id, turn_index, role, content, state_ref, created_at"
)


def _to_iso(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.astimezone().isoformat(timespec="seconds")
    return value


def _row_to_session(row: dict[str, Any]) -> Session:
    data = {key: _to_iso(row.get(key)) for key in (
        "session_id",
        "tenant_id",
        "patient_id",
        "kind",
        "owner",
        "title",
        "status",
        "case_id",
        "review_item_id",
        "version",
        "created_at",
        "updated_at",
        "expires_at",
        "deleted_at",
    )}
    return Session.model_validate(data)


def _row_to_message(row: dict[str, Any]) -> SessionMessage:
    content = row.get("content")
    if isinstance(content, str):
        content = json.loads(content)
    state_ref = row.get("state_ref")
    if isinstance(state_ref, str):
        state_ref = json.loads(state_ref)
    return SessionMessage.model_validate(
        {
            "message_id": row["message_id"],
            "session_id": row["session_id"],
            "turn_index": row["turn_index"],
            "role": row["role"],
            "content": content or {},
            "state_ref": state_ref,
            "created_at": _to_iso(row.get("created_at")),
        }
    )


class PostgresSessionStore:
    """PostgreSQL 会话存储；依赖 ``scripts/sql/002_sessions.sql`` 与 RLS。"""

    def __init__(
        self,
        dsn: str,
        tenant_id: str = "default",
        *,
        pool_min_size: int = 1,
        pool_max_size: int = 4,
    ):
        if not dsn:
            raise ValueError("PostgresSessionStore 需要 SESSION_DB_URL 或 MEMORY_DB_URL")
        self.dsn = dsn
        self.tenant_id = tenant_id or "default"
        self.pool_min_size = max(1, pool_min_size)
        self.pool_max_size = max(self.pool_min_size, pool_max_size)
        self._pool = None
        self._pool_lock = threading.Lock()

    def _get_pool(self):
        if self._pool is not None:
            return self._pool
        with self._pool_lock:
            if self._pool is None:
                try:
                    from psycopg.rows import dict_row
                    from psycopg_pool import ConnectionPool
                except ImportError as exc:  # pragma: no cover
                    raise RuntimeError(
                        "Postgres 会话后端需要 psycopg_pool：uv sync --extra postgres"
                    ) from exc
                self._pool = ConnectionPool(
                    self.dsn,
                    min_size=self.pool_min_size,
                    max_size=self.pool_max_size,
                    open=True,
                    kwargs={"row_factory": dict_row},
                )
        return self._pool

    @contextmanager
    def _connection(self):
        with self._get_pool().connection() as conn:
            conn.execute(
                "SELECT set_config('app.tenant_id', %s, true)",
                (self.tenant_id,),
            )
            yield conn

    def close(self) -> None:
        with self._pool_lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()

    def create(
        self,
        *,
        session_id: str,
        tenant_id: str,
        patient_id: str | None,
        kind: SessionKind,
        owner: str,
        title: str | None,
        case_id: str,
        expires_at: str,
    ) -> Session:
        now = _now()
        with self._connection() as conn:
            row = conn.execute(
                f"""
                INSERT INTO session (
                    session_id, tenant_id, patient_id, kind, owner, title,
                    status, case_id, expires_at, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, 'active', %s, %s, %s, %s)
                RETURNING {_SESSION_COLUMNS}
                """,
                (
                    session_id,
                    tenant_id,
                    patient_id,
                    kind,
                    owner,
                    title,
                    case_id,
                    expires_at,
                    now,
                    now,
                ),
            ).fetchone()
        assert row is not None
        return _row_to_session(row)

    def get(self, session_id: str, *, include_deleted: bool = False) -> Session | None:
        query = f"SELECT {_SESSION_COLUMNS} FROM session WHERE tenant_id = %s AND session_id = %s"
        if not include_deleted:
            query += " AND deleted_at IS NULL"
        with self._connection() as conn:
            row = conn.execute(query, (self.tenant_id, session_id)).fetchone()
        return _row_to_session(row) if row else None

    def get_by_case_id(self, case_id: str) -> Session | None:
        with self._connection() as conn:
            row = conn.execute(
                f"""
                SELECT {_SESSION_COLUMNS} FROM session
                WHERE tenant_id = %s AND case_id = %s AND deleted_at IS NULL
                ORDER BY created_at DESC LIMIT 1
                """,
                (self.tenant_id, case_id),
            ).fetchone()
        return _row_to_session(row) if row else None

    def get_by_review_item(self, review_item_id: str) -> Session | None:
        with self._connection() as conn:
            row = conn.execute(
                f"""
                SELECT {_SESSION_COLUMNS} FROM session
                WHERE tenant_id = %s AND review_item_id = %s AND deleted_at IS NULL
                ORDER BY created_at DESC LIMIT 1
                """,
                (self.tenant_id, review_item_id),
            ).fetchone()
        return _row_to_session(row) if row else None

    def list(
        self,
        *,
        tenant_id: str = "default",
        patient_id: str | None = None,
        status: str | None = None,
        owner: str | None = None,
        limit: int = 50,
        include_expired: bool = False,
        include_deleted: bool = False,
    ) -> list[Session]:
        del tenant_id  # 使用实例 tenant_id + RLS
        clauses = ["tenant_id = %s"]
        params: list[Any] = [self.tenant_id]
        if not include_deleted:
            clauses.append("deleted_at IS NULL")
        if patient_id is not None:
            clauses.append("patient_id = %s")
            params.append(patient_id)
        if status is not None:
            clauses.append("status = %s")
            params.append(status)
        elif not include_expired:
            clauses.append("status <> 'expired'")
        if owner is not None:
            clauses.append("owner = %s")
            params.append(owner)
        params.append(max(1, limit))
        query = (
            f"SELECT {_SESSION_COLUMNS} FROM session WHERE "
            + " AND ".join(clauses)
            + " ORDER BY created_at DESC LIMIT %s"
        )
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_row_to_session(row) for row in rows]

    def update(
        self,
        session_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> Session:
        unknown = set(fields) - _ALLOWED_UPDATE_FIELDS
        if unknown:
            raise ValueError(f"不允许更新的会话字段：{sorted(unknown)}")
        assignments = []
        params: list[Any] = []
        for key, value in fields.items():
            assignments.append(f"{key} = %s")
            params.append(value)
        assignments.append("updated_at = now()")
        assignments.append("version = version + 1")
        where = ["tenant_id = %s", "session_id = %s", "deleted_at IS NULL"]
        params.extend([self.tenant_id, session_id])
        if expected_version is not None:
            where.append("version = %s")
            params.append(expected_version)
        query = (
            f"UPDATE session SET {', '.join(assignments)} WHERE "
            + " AND ".join(where)
            + f" RETURNING {_SESSION_COLUMNS}"
        )
        with self._connection() as conn:
            row = conn.execute(query, params).fetchone()
            if row is None:
                exists = conn.execute(
                    "SELECT 1 FROM session WHERE tenant_id = %s AND session_id = %s "
                    "AND deleted_at IS NULL",
                    (self.tenant_id, session_id),
                ).fetchone()
        if row is None:
            if exists is None:
                raise SessionNotFound("会话不存在")
            raise SessionConflict("会话版本冲突，请刷新后重试")
        return _row_to_session(row)

    def append_message(
        self,
        *,
        session_id: str,
        role: MessageRole,
        content: dict[str, Any],
        state_ref: dict[str, Any] | None = None,
    ) -> SessionMessage:
        message_id = uuid4().hex
        now = _now()
        with self._connection() as conn:
            locked = conn.execute(
                "SELECT 1 FROM session WHERE tenant_id = %s AND session_id = %s "
                "AND deleted_at IS NULL FOR UPDATE",
                (self.tenant_id, session_id),
            ).fetchone()
            if locked is None:
                raise SessionNotFound("会话不存在")
            next_turn = conn.execute(
                "SELECT COALESCE(MAX(turn_index), 0) + 1 AS turn FROM session_message "
                "WHERE tenant_id = %s AND session_id = %s",
                (self.tenant_id, session_id),
            ).fetchone()["turn"]
            row = conn.execute(
                f"""
                INSERT INTO session_message (
                    message_id, tenant_id, session_id, turn_index, role,
                    content, state_ref, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
                RETURNING {_MESSAGE_COLUMNS}
                """,
                (
                    message_id,
                    self.tenant_id,
                    session_id,
                    next_turn,
                    role,
                    json.dumps(content, ensure_ascii=False),
                    json.dumps(state_ref, ensure_ascii=False)
                    if state_ref is not None
                    else None,
                    now,
                ),
            ).fetchone()
            conn.execute(
                "UPDATE session SET updated_at = %s WHERE tenant_id = %s AND session_id = %s",
                (now, self.tenant_id, session_id),
            )
        assert row is not None
        return _row_to_message(row)

    def list_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[SessionMessage]:
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_MESSAGE_COLUMNS} FROM session_message
                WHERE tenant_id = %s AND session_id = %s
                ORDER BY turn_index ASC
                """,
                (self.tenant_id, session_id),
            ).fetchall()
        messages = [_row_to_message(row) for row in rows]
        if limit is not None and limit > 0:
            return messages[-limit:]
        return messages

    def delete(self, session_id: str) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                """
                UPDATE session SET deleted_at = now(), updated_at = now(),
                    version = version + 1
                WHERE tenant_id = %s AND session_id = %s AND deleted_at IS NULL
                RETURNING session_id
                """,
                (self.tenant_id, session_id),
            ).fetchone()
        return row is not None

    def expire_stale(self, now: datetime) -> int:
        with self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE session
                SET status = 'expired', updated_at = now(), version = version + 1
                WHERE tenant_id = %s AND deleted_at IS NULL
                  AND status IN ('active', 'waiting_review')
                  AND expires_at <= %s
                """,
                (self.tenant_id, now),
            )
            return cursor.rowcount or 0

    def purge_expired(self, now: datetime) -> list[str]:
        self.expire_stale(now)
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT sm.session_id
                FROM session_message sm
                JOIN session s
                  ON s.tenant_id = sm.tenant_id AND s.session_id = sm.session_id
                WHERE s.tenant_id = %s
                  AND (s.deleted_at IS NOT NULL OR s.status = 'expired')
                """,
                (self.tenant_id,),
            ).fetchall()
            ids = [row["session_id"] for row in rows]
            if ids:
                conn.execute(
                    "DELETE FROM session_message WHERE tenant_id = %s AND session_id = ANY(%s)",
                    (self.tenant_id, ids),
                )
        return ids

    def stats(self) -> dict[str, Any]:
        with self._connection() as conn:
            status_rows = conn.execute(
                """
                SELECT status, COUNT(*) AS count FROM session
                WHERE tenant_id = %s AND deleted_at IS NULL
                GROUP BY status
                """,
                (self.tenant_id,),
            ).fetchall()
            message_row = conn.execute(
                "SELECT COUNT(*) AS count FROM session_message WHERE tenant_id = %s",
                (self.tenant_id,),
            ).fetchone()
        by_status = {row["status"]: int(row["count"]) for row in status_rows}
        return {
            "sessions": sum(by_status.values()),
            "by_status": by_status,
            "messages": int(message_row["count"]) if message_row else 0,
        }


class SessionService:
    """会话业务规则：TTL、状态推进、消息与清理。"""

    def __init__(self, store: SessionRepository, settings: Settings):
        self.store = store
        self.settings = settings

    @property
    def tenant_id(self) -> str:
        return self.settings.session_tenant_id or "default"

    def _expiry(self, now: datetime, created_at: datetime | None = None) -> str:
        ttl = timedelta(minutes=max(1, self.settings.session_ttl_minutes))
        max_life = timedelta(hours=max(1, self.settings.session_max_lifetime_hours))
        deadline = now + ttl
        if created_at is not None:
            deadline = min(deadline, created_at + max_life)
        else:
            deadline = min(deadline, now + max_life)
        return _iso(deadline)

    def _max_lifetime_expiry(self, created_at: datetime, now: datetime) -> str:
        max_life = timedelta(hours=max(1, self.settings.session_max_lifetime_hours))
        return _iso(min(created_at + max_life, now + max_life))

    def create(
        self,
        *,
        kind: SessionKind,
        patient_id: str | None,
        owner: str,
        title: str | None = None,
    ) -> Session:
        session_id = uuid4().hex
        now = _now()
        patient_id = (patient_id or "").strip() or None
        created = self.store.create(
            session_id=session_id,
            tenant_id=self.tenant_id,
            patient_id=patient_id,
            kind=kind,
            owner=owner,
            title=title,
            case_id=session_id,
            expires_at=self._expiry(now),
        )
        SESSION_EVENTS_TOTAL.inc({"event": "created"})
        return created

    def expire_stale(self, now: datetime | None = None) -> int:
        return self.store.expire_stale(now or _now())

    def get(self, session_id: str, *, include_deleted: bool = False) -> Session | None:
        self.expire_stale()
        return self.store.get(session_id, include_deleted=include_deleted)

    def get_by_case_id(self, case_id: str) -> Session | None:
        self.expire_stale()
        return self.store.get_by_case_id(case_id)

    def get_by_review_item(self, review_item_id: str) -> Session | None:
        self.expire_stale()
        return self.store.get_by_review_item(review_item_id)

    def list(
        self,
        *,
        patient_id: str | None = None,
        status: SessionStatus | None = None,
        owner: str | None = None,
        limit: int = 50,
        include_expired: bool = False,
    ) -> list[Session]:
        self.expire_stale()
        return self.store.list(
            tenant_id=self.tenant_id,
            patient_id=patient_id,
            status=status,
            owner=owner,
            limit=limit,
            include_expired=include_expired,
        )

    def update(
        self,
        session_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> Session:
        if fields.get("title") is not None:
            fields["title"] = str(fields["title"]).strip()[:120]
        return self.store.update(
            session_id, expected_version=expected_version, **fields
        )

    def extend_idle(self, session_id: str, *, expected_version: int | None = None) -> Session:
        session = self.store.get(session_id)
        if session is None:
            raise SessionNotFound("会话不存在")
        created = _parse_dt(session.created_at)
        return self.store.update(
            session_id,
            expected_version=expected_version,
            expires_at=self._expiry(_now(), created),
        )

    def mark_waiting_review(
        self,
        session_id: str,
        *,
        expected_version: int | None,
        review_item_id: str | None,
    ) -> Session:
        session = self.store.get(session_id)
        if session is None:
            raise SessionNotFound("会话不存在")
        created = _parse_dt(session.created_at)
        updated = self.store.update(
            session_id,
            expected_version=expected_version,
            status="waiting_review",
            review_item_id=review_item_id,
            expires_at=self._max_lifetime_expiry(created, _now()),
        )
        SESSION_EVENTS_TOTAL.inc({"event": "waiting_review"})
        return updated

    def mark_finished(
        self,
        session_id: str,
        *,
        expected_version: int | None,
        status: SessionStatus,
    ) -> Session:
        session = self.store.get(session_id)
        if session is None:
            raise SessionNotFound("会话不存在")
        created = _parse_dt(session.created_at)
        updated = self.store.update(
            session_id,
            expected_version=expected_version,
            status=status,
            expires_at=self._expiry(_now(), created),
        )
        SESSION_EVENTS_TOTAL.inc({"event": status})
        return updated

    def append_message(
        self,
        session_id: str,
        *,
        role: MessageRole,
        content: dict[str, Any],
        state_ref: dict[str, Any] | None = None,
    ) -> SessionMessage:
        return self.store.append_message(
            session_id=session_id,
            role=role,
            content=content,
            state_ref=state_ref,
        )

    def list_messages(
        self, session_id: str, *, limit: int | None = 200
    ) -> list[SessionMessage]:
        return self.store.list_messages(session_id, limit=limit)

    def delete(self, session_id: str) -> bool:
        deleted = self.store.delete(session_id)
        if deleted:
            SESSION_EVENTS_TOTAL.inc({"event": "deleted"})
        return deleted

    def cleanup_expired(self, now: datetime | None = None) -> int:
        """清理过期/已删除会话的消息与 checkpoint，返回清理的会话数。"""
        purged = self.store.purge_expired(now or _now())
        if not purged:
            return 0
        try:
            from .graph.emr_graph import get_checkpointer

            checkpointer = get_checkpointer()
            delete_thread = getattr(checkpointer, "delete_thread", None)
            if delete_thread is not None:
                for session_id in purged:
                    try:
                        delete_thread(session_id)
                    except Exception:  # noqa: BLE001 - 清理失败不影响主流程
                        logger.warning("清理会话 checkpoint 失败")
        except Exception:  # noqa: BLE001
            logger.warning("获取 checkpointer 失败，跳过 checkpoint 清理")
        SESSION_EVENTS_TOTAL.inc({"event": "expired_cleaned"}, len(purged))
        return len(purged)

    def build_history_context(
        self,
        session_id: str,
        *,
        max_turns: int | None = None,
        max_chars: int | None = None,
    ) -> str:
        """抽取式装配最近若干轮问答；按字符预算从最近往前取。"""
        max_turns = (
            self.settings.session_context_max_turns
            if max_turns is None
            else max_turns
        )
        max_chars = (
            self.settings.session_context_max_chars
            if max_chars is None
            else max_chars
        )
        messages = self.store.list_messages(session_id, limit=None)
        turns: list[tuple[str, str]] = []
        pending_question: str | None = None
        for message in messages:
            kind = message.content.get("type")
            if kind == "qa_question":
                pending_question = str(message.content.get("text") or "")
            elif kind == "qa_answer" and pending_question is not None:
                answer = str(message.content.get("answer") or "")
                turns.append((pending_question, answer))
                pending_question = None
        if max_turns > 0:
            turns = turns[-max_turns:]
        blocks: list[str] = []
        total = 0
        for question, answer in reversed(turns):
            block = f"医生问：{question}\n助手答：{answer}"
            if blocks and total + len(block) > max_chars:
                break
            if not blocks and len(block) > max_chars:
                block = block[-max_chars:]
            blocks.append(block)
            total += len(block)
        blocks.reverse()
        return "\n\n".join(blocks)

    def stats(self) -> dict[str, Any]:
        self.expire_stale()
        return self.store.stats()


def _build_store(settings: Settings) -> SessionRepository:
    if settings.session_backend == "postgres":
        dsn = settings.session_db_url or settings.memory_db_url
        if not dsn:
            raise ValueError(
                "SESSION_BACKEND=postgres 需要配置 SESSION_DB_URL 或 MEMORY_DB_URL"
            )
        return PostgresSessionStore(
            dsn,
            settings.session_tenant_id or "default",
            pool_min_size=settings.memory_pool_min_size,
            pool_max_size=settings.memory_pool_max_size,
        )
    return JsonSessionStore(settings.session_dir / "sessions.json")


@lru_cache(maxsize=1)
def get_session_store() -> SessionRepository:
    return _build_store(get_settings())


@lru_cache(maxsize=1)
def get_session_service() -> SessionService:
    return SessionService(get_session_store(), get_settings())


def clear_session_cache() -> None:
    get_session_service.cache_clear()
    get_session_store.cache_clear()
