"""本地药物相互作用查询工具。

失败分支：
- 少于 2 种药 → empty（没有可检查的组合）；
- 表格损坏 → error；
- 严重度/结构不合法 → invalid_response；
- 超时 → timeout。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from ..config import get_settings
from ..schemas.emr import Medication
from ..schemas.tools import DrugInteractionFinding
from ..validation.drug_matcher import get_drug_lexicon
from .base import ToolResult, run_tool

_ALLOWED_SEVERITIES = {"critical", "major", "minor"}


class DrugInteractionTool:
    def __init__(self, path: Path):
        self.path = path
        self.interactions: list[dict] = []
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        try:
            data = yaml.safe_load(self.path.read_text(encoding="utf-8"))
            for item in (data or {}).get("interactions", []):
                drugs = [str(drug).strip() for drug in item.get("drugs", []) if str(drug).strip()]
                severity = str(item.get("severity", "")).strip()
                if len(drugs) != 2:
                    raise ValueError("相互作用条目必须恰好包含 2 个药物")
                if severity not in _ALLOWED_SEVERITIES:
                    raise ValueError(f"非法严重度：{severity}")
                self.interactions.append(
                    {
                        "drugs": drugs,
                        "severity": severity,
                        "mechanism": str(item.get("mechanism", "")).strip(),
                        "recommendation": str(item.get("recommendation", "")).strip(),
                    }
                )
            if not self.interactions:
                raise ValueError("相互作用表为空")
        except Exception as exc:  # noqa: BLE001 - 延迟到工具调用时报告
            self.load_error = str(exc)

    @staticmethod
    def _validate(raw: object) -> dict:
        if not isinstance(raw, dict):
            raise TypeError("返回结果不是对象")
        findings = raw.get("findings", [])
        if not isinstance(findings, list):
            raise TypeError("findings 不是列表")
        checked_pairs = int(raw.get("checked_pairs", 0))
        parsed: list[DrugInteractionFinding] = []
        for item in findings:
            finding = (
                DrugInteractionFinding.model_validate(item)
                if isinstance(item, dict)
                else item
            )
            if not isinstance(finding, DrugInteractionFinding):
                raise TypeError("findings 包含非法条目")
            if len(finding.drugs) != 2:
                raise ValueError("finding 必须包含 2 个药物")
            if finding.severity not in _ALLOWED_SEVERITIES:
                raise ValueError(f"finding 严重度非法：{finding.severity}")
            parsed.append(finding)
        return {"findings": parsed, "checked_pairs": checked_pairs}

    def _check(self, medications: list[Medication]) -> dict:
        if self.load_error:
            raise RuntimeError(self.load_error)
        lexicon = get_drug_lexicon()
        names: list[str] = []
        for medication in medications:
            name = lexicon.resolve(medication.name)
            if name and name not in names:
                names.append(name)
        checked_pairs = len(names) * (len(names) - 1) // 2
        findings: list[dict] = []
        for entry in self.interactions:
            left, right = entry["drugs"]
            left_name = lexicon.resolve(left)
            right_name = lexicon.resolve(right)
            if left_name in names and right_name in names:
                findings.append(
                    {
                        "drugs": [left_name, right_name],
                        "severity": entry["severity"],
                        "mechanism": entry["mechanism"],
                        "recommendation": entry["recommendation"],
                        "source": "本地药物相互作用表（演示）",
                    }
                )
        return {"findings": findings, "checked_pairs": checked_pairs}

    def check(
        self,
        medications: list[Medication],
        timeout_seconds: float = 2.0,
    ) -> ToolResult:
        return run_tool(
            lambda: self._check(medications),
            timeout_seconds=timeout_seconds,
            empty_check=lambda data: data.get("checked_pairs", 0) == 0,
            validate=self._validate,
        )


@lru_cache(maxsize=1)
def get_drug_interaction_tool() -> DrugInteractionTool:
    return DrugInteractionTool(get_settings().drug_interaction_path)
