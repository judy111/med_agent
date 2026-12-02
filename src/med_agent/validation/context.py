"""LLM 校验节点的对话上下文选择。

校验 Agent 需要对照原文，但不需要整段对话。这里保留三类轮次：
1. 抽取结果里 evidence.turn 指向的证据轮次（无条件保留）；
2. 规则/工具问题涉及 section 的关键词命中轮次；
3. 抽取结果中的具体临床值命中的轮次。
"""

from __future__ import annotations

from ..context import (
    DialogueSelection,
    collect_strings,
    collect_turns,
    select_dialogue_turns,
)
from ..reextract import SECTION_KEYWORDS, section_for_field
from ..schemas.dialogue import Dialogue
from ..schemas.emr import EMRExtraction
from ..schemas.validation import ValidationReport


def select_validation_dialogue(
    dialogue: Dialogue,
    extraction: EMRExtraction,
    report: ValidationReport,
    *,
    max_chars: int,
    max_turns: int,
) -> DialogueSelection:
    keep_turns = collect_turns(extraction)

    keywords: list[str] = []
    sections = {
        section
        for item in [*report.issues, *report.diffs]
        if (section := section_for_field(item.field))
    }
    for section in sections:
        keywords.extend(SECTION_KEYWORDS.get(section, []))

    # 抽取出的药物名、剂量、查体值等，是最直接的相关性信号。
    keywords.extend(collect_strings(extraction)[:120])
    for issue in report.issues:
        if issue.source_quote:
            keywords.append(issue.source_quote)

    return select_dialogue_turns(
        dialogue,
        keywords,
        keep_turns=keep_turns,
        max_chars=max_chars,
        max_turns=max_turns,
        include_neighbors=1,
    )
