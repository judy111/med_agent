"""药物名称、别名与原文匹配。

核心目标：病历中出现的药物必须能在原始对话中找到；剂量/频次/途径也要
分别核对，不能因为药名存在就默认剂量有依据。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from ..config import get_settings
from ..schemas.emr import Medication
from ..schemas.validation import ValidationIssue
from .numeric import (
    dose_matches_text,
    frequency_canonical,
    frequency_variants,
    normalize_dose,
    normalize_for_match,
    route_canonical,
    route_variants,
)

_NEGATION_PREFIXES = (
    "否认",
    "没有",
    "未",
    "无",
    "停用",
    "停了",
    "停",
    "不再",
    "未服",
    "没吃",
    "不吃",
    "禁用",
)
_NEGATION_SUFFIXES = ("停药", "停用", "停了", "未服", "不吃", "不再服用")


@dataclass(frozen=True)
class DrugEntry:
    generic: str
    category: str | None
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class DrugMention:
    generic: str
    alias: str
    start: int
    end: int
    negated: bool


@dataclass(frozen=True)
class RecordDrugFinding:
    generic: str
    issue: ValidationIssue


class DrugLexicon:
    def __init__(self, path: Path):
        self.path = path
        self.entries: list[DrugEntry] = []
        self._alias_index: list[tuple[str, str, str]] = []
        self._load()

    def _load(self) -> None:
        data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        for item in data.get("drugs", []):
            generic = str(item.get("generic", "")).strip()
            if not generic:
                continue
            aliases = [generic, *[str(a).strip() for a in item.get("aliases", []) if str(a).strip()]]
            # 去重且保留原始写法
            seen: set[str] = set()
            unique_aliases: list[str] = []
            for alias in aliases:
                key = normalize_for_match(alias)
                if key and key not in seen:
                    seen.add(key)
                    unique_aliases.append(alias)
            entry = DrugEntry(
                generic=generic,
                category=str(item.get("category")) if item.get("category") else None,
                aliases=tuple(unique_aliases),
            )
            self.entries.append(entry)
            for alias in unique_aliases:
                normalized = normalize_for_match(alias)
                if len(normalized) >= 2:
                    self._alias_index.append((normalized, generic, alias))
        # 长的别名优先，避免“氨氯地平”先于“左旋氨氯地平”匹配。
        self._alias_index.sort(key=lambda item: len(item[0]), reverse=True)

    def resolve(self, name: str) -> str:
        """把药名解析成词典中的 generic；解析不到时返回原名。"""
        normalized = normalize_for_match(name)
        if not normalized:
            return name
        for alias_norm, generic, _ in self._alias_index:
            if normalized == alias_norm:
                return generic
        for alias_norm, generic, _ in self._alias_index:
            if alias_norm in normalized or normalized in alias_norm:
                return generic
        return name

    @staticmethod
    def _is_negated(normalized_text: str, start: int, end: int) -> bool:
        prefix = normalized_text[max(0, start - 15) : start]
        suffix = normalized_text[end : end + 12]
        # “没有吃过阿司匹林”需要看前几个字；“无药物过敏，服用阿司匹林”
        # 中否定词离药名较远，不能被误判。
        if any(token in prefix[-6:] for token in _NEGATION_PREFIXES):
            return True
        return bool(any(token in suffix for token in _NEGATION_SUFFIXES))

    def find_mentions(self, text: str) -> list[DrugMention]:
        normalized = normalize_for_match(text)
        if not normalized:
            return []
        candidates: list[tuple[int, int, str, str]] = []
        for alias_norm, generic, alias in self._alias_index:
            start = normalized.find(alias_norm)
            while start != -1:
                end = start + len(alias_norm)
                candidates.append((start, end, generic, alias))
                start = normalized.find(alias_norm, start + 1)

        # 同一位置优先保留更长的别名。
        candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        kept: list[tuple[int, int, str, str]] = []
        for candidate in candidates:
            start, end, _, _ = candidate
            if any(not (end <= other_start or start >= other_end) for other_start, other_end, _, _ in kept):
                continue
            kept.append(candidate)

        mentions: list[DrugMention] = []
        for start, end, generic, alias in kept:
            mentions.append(
                DrugMention(
                    generic=generic,
                    alias=alias,
                    start=start,
                    end=end,
                    negated=self._is_negated(normalized, start, end),
                )
            )
        return sorted(mentions, key=lambda item: item.start)

    def check_medication(
        self,
        medication: Medication,
        dialogue_text: str,
        field_prefix: str,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        normalized_dialogue = normalize_for_match(dialogue_text)
        generic = self.resolve(medication.name)
        mentions = [
            mention
            for mention in self.find_mentions(dialogue_text)
            if mention.generic == generic
        ]

        # 词典里没有的药名，也做一次直接子串匹配，避免漏掉新药。
        if not mentions:
            name_norm = normalize_for_match(medication.name)
            if name_norm and name_norm in normalized_dialogue:
                start = normalized_dialogue.find(name_norm)
                mentions = [
                    DrugMention(
                        generic=medication.name,
                        alias=medication.name,
                        start=start,
                        end=start + len(name_norm),
                        negated=self._is_negated(normalized_dialogue, start, start + len(name_norm)),
                    )
                ]

        if not mentions:
            issues.append(
                ValidationIssue(
                    field=f"{field_prefix}.name",
                    severity="critical",
                    type="drug_not_in_source",
                    message=f"病历记录的药物“{medication.name}”未在原始对话中出现。",
                    suggestion="删除该药，或向患者核实后由医生手工补充。",
                )
            )
            return issues

        active_mentions = [mention for mention in mentions if not mention.negated]
        if not active_mentions:
            issues.append(
                ValidationIssue(
                    field=f"{field_prefix}.name",
                    severity="critical",
                    type="negation_conflict",
                    message=(
                        f"原始对话提到“{medication.name}”，但处于停药/未服药/否认用药语境，"
                        "病历将其记录为在用药物。"
                    ),
                    suggestion="核对用药状态，改为“已停用”或删除。",
                )
            )
            return issues

        anchor = active_mentions[0]
        window = normalized_dialogue[max(0, anchor.start - 80) : min(len(normalized_dialogue), anchor.end + 80)]

        if medication.dose:
            dose_norm = normalize_dose(medication.dose)
            if (
                dose_norm
                and dose_norm not in window
                and not dose_matches_text(medication.dose, window)
            ):
                issues.append(
                    ValidationIssue(
                        field=f"{field_prefix}.dose",
                        severity="major",
                        type="dose_not_in_source",
                        message=(
                            f"药物“{medication.name}”的剂量“{medication.dose}”未能在原文对应位置找到依据。"
                        ),
                        suggestion="删除该剂量或向患者核实；不要自动补常用剂量。",
                    )
                )

        if medication.frequency:
            canonical = frequency_canonical(medication.frequency)
            variants = frequency_variants(canonical) | {medication.frequency}
            normalized_variants = [normalize_for_match(v) for v in variants if v]
            if not any(variant and variant in window for variant in normalized_variants):
                issues.append(
                    ValidationIssue(
                        field=f"{field_prefix}.frequency",
                        severity="major",
                        type="frequency_not_in_source",
                        message=(
                            f"药物“{medication.name}”的频次“{medication.frequency}”未能在原文对应位置找到依据。"
                        ),
                        suggestion="删除该频次或向患者核实。",
                    )
                )

        if medication.route:
            canonical = route_canonical(medication.route)
            variants = route_variants(canonical) | {medication.route}
            normalized_variants = [normalize_for_match(v) for v in variants if v]
            if not any(variant and variant in window for variant in normalized_variants):
                issues.append(
                    ValidationIssue(
                        field=f"{field_prefix}.route",
                        severity="minor",
                        type="route_not_in_source",
                        message=f"药物“{medication.name}”的给药途径未能在原文中找到明确依据。",
                        suggestion="删除途径或向患者核实。",
                    )
                )

        if medication.duration:
            duration_norm = normalize_for_match(medication.duration)
            if duration_norm and duration_norm not in window:
                issues.append(
                    ValidationIssue(
                        field=f"{field_prefix}.duration",
                        severity="minor",
                        type="duration_not_in_source",
                        message=f"药物“{medication.name}”的用药时长未能在原文中找到明确依据。",
                        suggestion="删除时长或向患者核实。",
                    )
                )

        return issues

    def scan_record_drugs(self, record_text: str, dialogue_text: str) -> list[RecordDrugFinding]:
        """独立扫描生成的病历文本，防止模板或后续编辑引入原文没有的药。"""
        record_mentions = self.find_mentions(record_text)
        dialogue_mentions = self.find_mentions(dialogue_text)
        by_generic: dict[str, list[DrugMention]] = {}
        for mention in dialogue_mentions:
            by_generic.setdefault(mention.generic, []).append(mention)

        findings: list[RecordDrugFinding] = []
        seen: set[str] = set()
        for mention in record_mentions:
            generic = mention.generic
            if generic in seen:
                continue
            seen.add(generic)
            source_mentions = by_generic.get(generic, [])
            if not source_mentions:
                findings.append(
                    RecordDrugFinding(
                        generic=generic,
                        issue=ValidationIssue(
                            field="record.medications",
                            severity="critical",
                            type="drug_not_in_source",
                            message=f"生成的病历中提到“{generic}”，但原始对话未出现该药。",
                            suggestion="删除该药或向患者核实。",
                        ),
                    )
                )
                continue
            if not mention.negated and not any(not item.negated for item in source_mentions):
                findings.append(
                    RecordDrugFinding(
                        generic=generic,
                        issue=ValidationIssue(
                            field="record.medications",
                            severity="critical",
                            type="negation_conflict",
                            message=(
                                f"原始对话中“{generic}”仅出现在停药/否认语境，"
                                "生成的病历却按在用药物记录。"
                            ),
                            suggestion="核对用药状态，改为“已停用”或删除。",
                        ),
                    )
                )
        return findings


@lru_cache(maxsize=1)
def get_drug_lexicon() -> DrugLexicon:
    return DrugLexicon(get_settings().drug_lexicon_path)
