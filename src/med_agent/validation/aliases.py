"""疾病与过敏的别名/等价类表。

规则校验和 LLM 异议复核共用同一套等价类，避免"抽取写了规范名、
原文说了别名"被误判为无依据。
"""

from __future__ import annotations

from .numeric import normalize_for_match

# 口语/别名 → 规范诊断名。生产可换成医院的诊断同义词表。
CONDITION_ALIASES: dict[str, list[str]] = {
    "高血压": ["血压高", "高血压病", "原发性高血压"],
    "高脂血症": ["血脂高", "血脂异常", "高胆固醇血症"],
    "心房颤动": ["房颤", "心房纤颤"],
    "心力衰竭": ["心衰", "充血性心力衰竭"],
    "冠心病": ["冠状动脉粥样硬化性心脏病", "稳定性冠心病"],
    "糖尿病": ["2型糖尿病", "二型糖尿病"],
}

# 演示用交叉过敏类别；生产应接入医院过敏字典/药品知识库。
ALLERGY_CLASS_MEMBERS: dict[str, list[str]] = {
    "青霉素": [
        "青霉素",
        "青霉素V",
        "苄星青霉素",
        "阿莫西林",
        "氨苄西林",
        "哌拉西林",
        "阿莫西林克拉维酸",
        "哌拉西林他唑巴坦",
    ],
    "头孢": ["头孢", "头孢呋辛", "头孢曲松", "头孢他啶", "头孢克肟"],
    "磺胺": ["磺胺", "复方磺胺甲噁唑", "磺胺甲噁唑"],
}


def condition_equivalence_class(name: str) -> set[str]:
    """返回同一疾病等价类下的所有归一化名称（含规范名与别名）。"""
    normalized = normalize_for_match(name)
    if not normalized:
        return set()
    for canonical, aliases in CONDITION_ALIASES.items():
        members = {
            normalize_for_match(canonical),
            *(normalize_for_match(alias) for alias in aliases),
        }
        members.discard("")
        if normalized in members:
            return members
    return {normalized}


def condition_matches(left: str, right: str) -> bool:
    return bool(condition_equivalence_class(left) & condition_equivalence_class(right))


def allergy_class_members(allergy: str) -> list[str]:
    """返回过敏原所属类别下的所有成员；未登记类别时只返回自身。"""
    normalized_allergy = normalize_for_match(allergy)
    for main, members in ALLERGY_CLASS_MEMBERS.items():
        normalized_members = [normalize_for_match(item) for item in members]
        if normalize_for_match(main) in normalized_allergy or any(
            member in normalized_allergy for member in normalized_members if member
        ):
            return members
    return [allergy]
