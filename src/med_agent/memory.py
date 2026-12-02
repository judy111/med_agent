"""按患者 scope 隔离的记忆存储。

演示用 JSON 文件，生产可替换为 Redis/Postgres；接口保持 recall / write。
scope_id 只用于文件哈希，不直接拼路径，避免路径穿越。
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from .config import get_settings
from .schemas.emr import EMRExtraction
from .schemas.memory import MemoryWriteResult, PatientMemory

logger = logging.getLogger(__name__)

_PLACEHOLDERS = {"", "无", "没有", "否认", "不详", "未发现", "-", "【待补充】"}


class MemoryStore:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, scope_id: str) -> Path:
        digest = hashlib.sha256(scope_id.encode("utf-8")).hexdigest()[:32]
        return self.base_dir / f"{digest}.json"

    def recall(self, scope_id: str | None) -> PatientMemory:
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

    @staticmethod
    def _clean(values: list[str]) -> list[str]:
        result: list[str] = []
        for value in values:
            value = (value or "").strip()
            if value in _PLACEHOLDERS:
                continue
            if value not in result:
                result.append(value)
        return result

    def write(
        self,
        scope_id: str,
        extraction: EMRExtraction,
        case_id: str | None = None,
    ) -> MemoryWriteResult:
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
    ) -> MemoryWriteResult:
        try:
            parsed = EMRExtraction.model_validate(extraction)
        except Exception as exc:  # noqa: BLE001
            return MemoryWriteResult(
                written=False, scope_id=scope_id, message=f"抽取数据无法解析：{exc}"
            )
        return self.write(scope_id, parsed, case_id)

    def _save(self, memory: PatientMemory) -> None:
        path = self._path(memory.scope_id)
        temp = path.with_suffix(".tmp")
        temp.write_text(
            memory.model_dump_json(indent=2),
            encoding="utf-8",
        )
        temp.replace(path)


@lru_cache(maxsize=1)
def get_memory_store() -> MemoryStore:
    return MemoryStore(get_settings().memory_dir)
