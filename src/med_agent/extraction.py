"""抽取 Agent 的公共入口，供状态机、定向重抽和评测共用。"""

from __future__ import annotations

import json

from .config import get_settings
from .context import DialogueSelection, select_dialogue_turns
from .llm import structured_call
from .mock import mock_extract
from .prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    EXTRACTION_USER_TEMPLATE,
    TARGETED_EXTRACTION_SYSTEM_PROMPT,
    TARGETED_EXTRACTION_USER_TEMPLATE,
)
from .reextract import SECTION_KEYWORDS
from .schemas.dialogue import Dialogue, parse_dialogue
from .schemas.emr import EMRExtraction

# 抽取阶段需要保留的临床线索。科室关键词来自 reextract，其余是剂量、否定、
# 时间等容易决定事实含义的标记。
_EXTRACTION_CUES = (
    "mg",
    "毫克",
    "克",
    "片",
    "粒",
    "胶囊",
    "口服",
    "静滴",
    "静推",
    "吸入",
    "qd",
    "bid",
    "tid",
    "qn",
    "每天",
    "每日",
    "每次",
    "睡前",
    "mmHg",
    "次/分",
    "mmol",
    "μmol",
    "umol",
    "岁",
    "个月",
    "周",
    "天前",
    "天后",
    "小时",
    "分钟",
    "没有",
    "否认",
    "未",
    "无",
    "停",
    "过敏",
    "手术",
    "支架",
    "搭桥",
)


def _extraction_keywords() -> list[str]:
    keywords = [keyword for values in SECTION_KEYWORDS.values() for keyword in values]
    keywords.extend(_EXTRACTION_CUES)
    return list(dict.fromkeys(keywords))


def _full_selection(dialogue: Dialogue) -> DialogueSelection:
    full_text = dialogue.render_with_turns()
    turns = [turn.turn for turn in dialogue.turns]
    return DialogueSelection(
        text=full_text,
        turns=turns,
        context_chars=len(full_text),
        dialogue_chars=len(full_text),
        total_turns=len(turns),
    )


def prepare_dialogue_for_extraction(
    dialogue: Dialogue,
    *,
    max_chars: int | None = None,
    max_turns: int | None = None,
) -> DialogueSelection:
    """对话超过预算时，只保留含临床线索的轮次（含相邻问答）。"""
    settings = get_settings()
    limit = settings.extraction_max_context_chars if max_chars is None else max_chars
    turn_limit = (
        settings.extraction_max_context_turns if max_turns is None else max_turns
    )
    full_text = dialogue.render_with_turns()
    if limit <= 0 or len(full_text) <= limit:
        return _full_selection(dialogue)

    selection = select_dialogue_turns(
        dialogue,
        _extraction_keywords(),
        max_chars=limit,
        max_turns=turn_limit,
        include_neighbors=1,
    )
    if not selection.text:
        return _full_selection(dialogue)

    note = (
        "（对话较长，以下为与临床信息相关的轮次摘录，轮次编号保留；"
        "未列出的轮次未提供给模型。）\n"
    )
    text = note + selection.text
    return DialogueSelection(
        text=text,
        turns=selection.turns,
        context_chars=len(text),
        dialogue_chars=selection.dialogue_chars,
        total_turns=selection.total_turns,
    )


def extract_emr(dialogue: Dialogue, memory_context: str = "") -> EMRExtraction:
    if get_settings().is_mock:
        return mock_extract(dialogue)
    prepared = prepare_dialogue_for_extraction(dialogue)
    user_prompt = EXTRACTION_USER_TEMPLATE.format(
        dialogue=prepared.text,
        memory_context=memory_context or "（无历史约束）",
    )
    return structured_call(EMRExtraction, EXTRACTION_SYSTEM_PROMPT, user_prompt)


def extract_targeted(
    focus_section: str,
    context: str,
    current_section: dict,
    issues: list[str],
) -> EMRExtraction:
    """只给相关片段和待重抽部分，要求模型定向重抽。"""
    if get_settings().is_mock:
        # 离线模式：在裁剪后的片段上跑启发式抽取，仍然只保留目标部分。
        return mock_extract(parse_dialogue(context))

    user_prompt = TARGETED_EXTRACTION_USER_TEMPLATE.format(
        focus_section=focus_section,
        issues="\n".join(f"- {item}" for item in issues) or "（无）",
        current_json=json.dumps(current_section, ensure_ascii=False, indent=2),
        context=context,
    )
    return structured_call(
        EMRExtraction, TARGETED_EXTRACTION_SYSTEM_PROMPT, user_prompt
    )
