"""定向重抽：字段定位、上下文裁剪、section 级合并。

关键点：只把与失败字段相关的原文片段送入模型，而不是整段对话。
"""

from __future__ import annotations

from dataclasses import dataclass

from .context import select_dialogue_turns
from .schemas.dialogue import Dialogue
from .schemas.emr import EMRExtraction

SECTION_PREFIXES = {
    "patient": "patient",
    "chief_complaint": "chief_complaint",
    "present_illness": "present_illness",
    "past_history": "past_history",
    "personal_history": "personal_history",
    "family_history": "family_history",
    "physical_exam": "physical_exam",
    "auxiliary_exams": "auxiliary_exams",
}

SECTION_LABELS = {
    "patient": "患者信息",
    "chief_complaint": "主诉",
    "present_illness": "现病史",
    "past_history": "既往史（仅疾病史）",
    "personal_history": "个人史",
    "family_history": "家族史",
    "physical_exam": "体格检查",
    "auxiliary_exams": "辅助检查",
}

SECTION_KEYWORDS = {
    "patient": ["岁", "男", "女", "姓名"],
    "chief_complaint": ["胸闷", "胸痛", "心悸", "心慌", "气短", "头晕", "水肿", "乏力"],
    "present_illness": [
        "胸闷",
        "胸痛",
        "心悸",
        "心慌",
        "气短",
        "头晕",
        "水肿",
        "乏力",
        "活动",
        "休息",
        "缓解",
        "加重",
        "出汗",
        "晕厥",
    ],
    "past_history": [
        "高血压",
        "糖尿病",
        "冠心病",
        "心梗",
        "心衰",
        "房颤",
        "高血脂",
        "过敏",
        "手术",
        "支架",
        "搭桥",
    ],
    "personal_history": ["吸烟", "抽烟", "烟", "酒", "职业", "居住"],
    "family_history": ["父亲", "母亲", "兄弟", "姐妹", "子女", "家族", "遗传"],
    "physical_exam": ["血压", "心率", "查体", "听诊", "mmHg", "次/分"],
    "auxiliary_exams": [
        "心电图",
        "彩超",
        "超声",
        "CT",
        "造影",
        "化验",
        "检查",
        "血脂",
        "血糖",
        "肌钙蛋白",
    ],
}

MAX_CONTEXT_CHARS = 1200
MAX_CONTEXT_TURNS = 4


@dataclass(frozen=True)
class ContextSelection:
    context: str
    turns: list[int]
    context_chars: int
    dialogue_chars: int


def section_for_field(field_path: str) -> str | None:
    root = field_path.split(".", 1)[0].split("[", 1)[0]
    return SECTION_PREFIXES.get(root)


def current_section_payload(extraction: EMRExtraction, section: str) -> dict:
    data = extraction.model_dump(mode="json")
    if section == "past_history":
        return {
            "conditions": data["past_history"].get("conditions", []),
            "evidence": data["past_history"].get("evidence", []),
        }
    return data.get(section, {})


_section_current = current_section_payload


def _section_values(extraction: EMRExtraction, section: str) -> list[str]:
    data = _section_current(extraction, section)
    values: list[str] = []

    def walk(value: object) -> None:
        if isinstance(value, str) and value.strip():
            values.append(value.strip())
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(data)
    return values[:40]


def select_context(
    dialogue: Dialogue,
    extraction: EMRExtraction,
    fields: list[str],
    max_chars: int = MAX_CONTEXT_CHARS,
) -> ContextSelection:
    sections = {section_for_field(field) for field in fields}
    sections.discard(None)
    keywords: list[str] = []
    for section in sections:
        keywords.extend(SECTION_KEYWORDS.get(section, []))
        keywords.extend(_section_values(extraction, section))

    selection = select_dialogue_turns(
        dialogue,
        keywords,
        max_chars=max_chars,
        max_turns=MAX_CONTEXT_TURNS,
    )
    return ContextSelection(
        context=selection.text,
        turns=selection.turns,
        context_chars=selection.context_chars,
        dialogue_chars=selection.dialogue_chars,
    )


def _confidence_update(
    original: EMRExtraction,
    candidate: EMRExtraction,
    section: str,
) -> dict[str, float]:
    confidence = dict(original.confidence)
    if section == "past_history":
        prefix = "past_history.conditions"
        confidence = {
            key: value
            for key, value in confidence.items()
            if not key.startswith(prefix)
        }
        for key, value in candidate.confidence.items():
            if key.startswith(prefix):
                confidence[key] = value
        return confidence
    prefix = f"{section}."
    confidence = {
        key: value for key, value in confidence.items() if not key.startswith(prefix)
    }
    for key, value in candidate.confidence.items():
        if key.startswith(prefix) or key == section:
            confidence[key] = value
    return confidence


def merge_section(
    original: EMRExtraction,
    candidate: EMRExtraction,
    section: str,
) -> tuple[EMRExtraction, bool]:
    data = original.model_dump(mode="json")
    candidate_data = candidate.model_dump(mode="json")

    if section == "past_history":
        new_conditions = candidate_data["past_history"].get("conditions", [])
        if not new_conditions:
            return original, False
        data["past_history"]["conditions"] = new_conditions
        # 只替换条件相关 evidence，保留用药/过敏/手术证据。
        condition_evidence = candidate_data["past_history"].get("evidence", [])
        if condition_evidence:
            data["past_history"]["evidence"] = condition_evidence
    else:
        candidate_section = candidate_data.get(section)
        if not candidate_section:
            return original, False
        if not any(candidate_section.values()):
            return original, False
        data[section] = candidate_section

    data["confidence"] = _confidence_update(original, candidate, section)
    merged = EMRExtraction.model_validate(data)
    changed = merged.model_dump(exclude={"confidence"}) != original.model_dump(
        exclude={"confidence"}
    )
    return merged, changed
