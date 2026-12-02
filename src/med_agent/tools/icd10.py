"""术语标准化工具：口语化诊断 → ICD-10。

失败分支：
- 无输入 → empty；
- 找不到/低相似度 → 该条 needs_manual_coding（不是工具失败）；
- 词表损坏 → error；
- 返回格式/编码不合法 → invalid_response；
- 执行超时 → timeout。
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import yaml

from ..config import get_settings
from ..schemas.tools import TermMapping
from ..validation.numeric import normalize_for_match
from .base import ToolResult, run_tool

_ICD10_RE = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$")


class ICD10Tool:
    def __init__(self, path: Path):
        self.path = path
        self.entries: list[dict] = []
        self.alias_index: dict[str, dict] = {}
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        try:
            data = yaml.safe_load(self.path.read_text(encoding="utf-8"))
            for item in (data or {}).get("terms", []):
                code = str(item.get("code", "")).strip()
                name = str(item.get("name", "")).strip()
                aliases = [str(alias).strip() for alias in item.get("aliases", []) if str(alias).strip()]
                if not code or not name:
                    raise ValueError("ICD-10 条目缺少 code/name")
                if not _ICD10_RE.match(code):
                    raise ValueError(f"非法 ICD-10 编码：{code}")
                entry = {"code": code, "name": name, "aliases": [name, *aliases]}
                self.entries.append(entry)
                for alias in entry["aliases"]:
                    normalized = normalize_for_match(alias)
                    if normalized:
                        self.alias_index[normalized] = entry
            if not self.entries:
                raise ValueError("ICD-10 词表为空")
        except Exception as exc:  # noqa: BLE001 - 延迟到工具调用时报告
            self.load_error = str(exc)

    def _validate(self, raw: object) -> list[TermMapping]:
        if not isinstance(raw, list):
            raise TypeError("返回结果不是列表")
        result = [TermMapping.model_validate(item) if isinstance(item, dict) else item for item in raw]
        for item in result:
            if not isinstance(item, TermMapping):
                raise TypeError("返回结果包含非法条目")
            if item.status == "mapped":
                if not item.code or not _ICD10_RE.match(item.code):
                    raise ValueError(f"映射结果编码不合法：{item.code}")
                if not item.standard_name:
                    raise ValueError("映射结果缺少标准名称")
        return result

    def _lookup(self, terms: list[str]) -> list[TermMapping]:
        if self.load_error:
            raise RuntimeError(self.load_error)
        mappings: list[TermMapping] = []
        for term in terms:
            normalized = normalize_for_match(term)
            if not normalized:
                continue
            entry = self.alias_index.get(normalized)
            if entry is None:
                best_ratio = 0.0
                best_entry = None
                for alias, candidate in self.alias_index.items():
                    if abs(len(alias) - len(normalized)) > 4:
                        continue
                    ratio = SequenceMatcher(None, normalized, alias).ratio()
                    if ratio > best_ratio:
                        best_ratio, best_entry = ratio, candidate
                if best_entry is not None and best_ratio >= 0.86:
                    entry = best_entry
                else:
                    mappings.append(
                        TermMapping(
                            term=term,
                            status="needs_manual_coding",
                            confidence=round(best_ratio, 2),
                            note="未找到可靠 ICD-10 映射，请病案编码员人工确认",
                        )
                    )
                    continue
            mappings.append(
                TermMapping(
                    term=term,
                    standard_name=entry["name"],
                    code=entry["code"],
                    status="mapped",
                    confidence=1.0 if normalized in self.alias_index else 0.86,
                    note="演示映射，需编码员确认",
                )
            )
        return mappings

    def lookup(self, terms: list[str], timeout_seconds: float = 2.0) -> ToolResult:
        cleaned = [term.strip() for term in terms if term and term.strip()]
        return run_tool(
            lambda: self._lookup(cleaned),
            timeout_seconds=timeout_seconds,
            empty_check=lambda data: not data,
            validate=self._validate,
        )


@lru_cache(maxsize=1)
def get_icd10_tool() -> ICD10Tool:
    return ICD10Tool(get_settings().icd10_path)
