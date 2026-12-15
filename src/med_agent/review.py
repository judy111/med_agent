"""文件版人工复核队列（演示用）。

生产可替换为数据库/工单系统；接口保持 enqueue/list/get/update/resolve。
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from .config import get_settings
from .schemas.review import (
    ReviewAuditEntry,
    ReviewEvidence,
    ReviewFieldChange,
    ReviewItem,
)
from .schemas.validation import FieldDiff


class ReviewQueueConflict(RuntimeError):
    """条目已处理或状态不允许当前操作。"""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class ReviewQueue:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self.path.exists():
            self._write([])

    def _read(self) -> list[ReviewItem]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [ReviewItem.model_validate(item) for item in raw]
        except Exception:  # noqa: BLE001 - 队列损坏时返回空，避免阻断主流程
            return []

    def _write(self, items: list[ReviewItem]) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps([item.model_dump(mode="json") for item in items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp.replace(self.path)

    def enqueue(
        self,
        *,
        reason: str,
        record_markdown: str,
        extraction: dict,
        diffs: list[FieldDiff],
        high_risk_fields: list[str],
        patient_scope: str | None,
        case_id: str | None,
        guideline_evidence: ReviewEvidence | None = None,
    ) -> ReviewItem:
        with self._lock:
            items = self._read()
            if case_id:
                existing = next(
                    (
                        item
                        for item in items
                        if item.case_id == case_id and item.status == "pending"
                    ),
                    None,
                )
                if existing is not None:
                    return existing
            item = ReviewItem(
                item_id=uuid4().hex[:12],
                created_at=_now(),
                patient_scope=patient_scope,
                case_id=case_id,
                reason=reason,
                high_risk_fields=high_risk_fields,
                diffs=diffs,
                record_markdown=record_markdown,
                extraction=extraction,
                original_record_markdown=record_markdown,
                original_extraction=json.loads(json.dumps(extraction, ensure_ascii=False)),
                guideline_evidence=guideline_evidence or ReviewEvidence(),
                status="pending",
            )
            items.append(item)
            self._write(items)
            return item

    def list(self, limit: int = 50) -> list[ReviewItem]:
        items = self._read()
        return sorted(items, key=lambda item: item.created_at, reverse=True)[:limit]

    def get(self, item_id: str) -> ReviewItem | None:
        return next((item for item in self._read() if item.item_id == item_id), None)

    def update(
        self,
        item_id: str,
        *,
        extraction: dict | None = None,
        record_markdown: str | None = None,
        actor: str = "doctor",
        note: str = "",
        changes: list[ReviewFieldChange] | None = None,
    ) -> ReviewItem | None:
        """保存复核修改；只允许 pending 条目，并写审计记录。"""
        with self._lock:
            items = self._read()
            for index, item in enumerate(items):
                if item.item_id != item_id:
                    continue
                if item.status != "pending":
                    raise ReviewQueueConflict("该复核条目已处理，不能再修改")
                if not item.original_extraction:
                    item.original_extraction = json.loads(
                        json.dumps(item.extraction, ensure_ascii=False)
                    )
                if not item.original_record_markdown:
                    item.original_record_markdown = item.record_markdown
                if extraction is not None:
                    item.extraction = extraction
                if record_markdown is not None:
                    item.record_markdown = record_markdown
                item.updated_at = _now()
                item.updated_by = actor
                item.audits.append(
                    ReviewAuditEntry(
                        at=item.updated_at,
                        actor=actor,
                        action="update",
                        note=note,
                        changes=changes or [],
                    )
                )
                items[index] = item
                self._write(items)
                return item
        return None

    def resolve(
        self,
        item_id: str,
        decision: str,
        *,
        actor: str = "doctor",
        note: str = "",
    ) -> ReviewItem | None:
        with self._lock:
            items = self._read()
            for index, item in enumerate(items):
                if item.item_id != item_id:
                    continue
                if item.status != "pending":
                    raise ReviewQueueConflict("该复核条目已处理")
                item.status = "approved" if decision == "approved" else "rejected"
                item.resolved_at = _now()
                item.audits.append(
                    ReviewAuditEntry(
                        at=item.resolved_at,
                        actor=actor,
                        action="approve" if decision == "approved" else "reject",
                        note=note,
                    )
                )
                items[index] = item
                self._write(items)
                return item
        return None


@lru_cache(maxsize=1)
def get_review_queue() -> ReviewQueue:
    return ReviewQueue(get_settings().review_queue_path)
