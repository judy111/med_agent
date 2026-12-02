"""上下文预算与抽取式压缩工具。

医疗场景的压缩必须是**抽取式**的：只选择原文轮次，不改写、不摘要临床事实，
并保留轮次编号，保证 ``evidence.quote`` 仍然可以回溯到原对话。

这里的工具是通用的：
- ``estimate_tokens`` 用于调用前的 token 预算检查；
- ``select_dialogue_turns`` 用于抽取 / LLM 校验等需要缩窄对话上下文的节点；
- ``collect_turns`` / ``collect_strings`` 用于从结构化抽取结果里收集证据轮次和关键词。
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

from .schemas.dialogue import Dialogue
from .validation.numeric import normalize_for_match

_CJK_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def estimate_tokens(text: str) -> int:
    """保守估算 token 数：1 个 CJK 字符约 1 token，4 个其他字符约 1 token。"""
    if not text:
        return 0
    cjk_chars = len(_CJK_RE.findall(text))
    other_chars = len(text) - cjk_chars
    return cjk_chars + math.ceil(other_chars / 4)


@dataclass(frozen=True)
class DialogueSelection:
    """一次抽取式选择的结果；``text`` 可直接拼进 prompt。"""

    text: str
    turns: list[int]
    context_chars: int
    dialogue_chars: int
    total_turns: int

    @property
    def compressed(self) -> bool:
        return len(self.turns) < self.total_turns


def _score_turn(text: str, keywords: list[str]) -> int:
    normalized = normalize_for_match(text)
    score = 0
    for keyword in keywords:
        if keyword and keyword in normalized:
            score += 2 if len(keyword) >= 2 else 1
    return score


def select_dialogue_turns(
    dialogue: Dialogue,
    keywords: Iterable[str] = (),
    *,
    keep_turns: Iterable[int] = (),
    max_chars: int = 12_000,
    max_turns: int = 24,
    include_neighbors: int = 0,
) -> DialogueSelection:
    """按关键词打分选择相关轮次，``keep_turns`` 中的轮次无条件保留。

    - ``keep_turns`` 用于证据轮次：无论预算如何都保留，避免校验时丢失依据；
    - ``include_neighbors`` 会把选中轮次的前后几轮一并带入，避免把问答拆开
      （例如患者回答“没有，停了”必须保留上一句医生问的是哪种药）；
    - 不截断单条轮次文本，宁可少选几轮，也不破坏原文的逐字可回溯性。
    """
    full_text = dialogue.render_with_turns()
    dialogue_chars = len(full_text)
    turns = dialogue.turns
    if not turns:
        return DialogueSelection("", [], 0, 0, 0)

    normalized_keywords = [
        normalize_for_match(keyword) for keyword in keywords
    ]
    normalized_keywords = [
        keyword for keyword in dict.fromkeys(normalized_keywords) if keyword
    ]

    keep_turn_numbers = {int(turn) for turn in keep_turns if isinstance(turn, int)}
    keep_indices = {
        index for index, turn in enumerate(turns) if turn.turn in keep_turn_numbers
    }

    scored = [
        (score, index)
        for index, turn in enumerate(turns)
        if (score := _score_turn(turn.text, normalized_keywords)) > 0
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))

    remaining = max(max_turns - len(keep_indices), 0)
    chosen = set(keep_indices)
    for _, index in scored:
        if remaining <= 0:
            break
        if index in chosen:
            continue
        chosen.add(index)
        remaining -= 1

    if include_neighbors > 0:
        for index in list(chosen):
            for offset in range(1, include_neighbors + 1):
                for neighbor in (index - offset, index + offset):
                    if 0 <= neighbor < len(turns):
                        chosen.add(neighbor)

    lines: list[str] = []
    selected_turns: list[int] = []
    used_chars = 0
    for index in sorted(chosen):
        turn = turns[index]
        line = f"[{turn.turn}] {turn.speaker}：{turn.text}"
        if index not in keep_indices and lines and used_chars + len(line) > max_chars:
            continue
        lines.append(line)
        selected_turns.append(turn.turn)
        used_chars += len(line) + 1

    text = "\n".join(lines)
    return DialogueSelection(
        text=text,
        turns=selected_turns,
        context_chars=len(text),
        dialogue_chars=dialogue_chars,
        total_turns=len(turns),
    )


def collect_turns(value: object) -> list[int]:
    """递归收集结构化结果中所有 ``turn`` 字段（Pydantic 模型 / dict / list）。"""
    found: set[int] = set()

    def walk(item: object) -> None:
        if hasattr(item, "model_dump"):
            walk(item.model_dump(mode="json"))  # type: ignore[union-attr]
        elif isinstance(item, dict):
            turn = item.get("turn")
            if isinstance(turn, int):
                found.add(turn)
            for child in item.values():
                walk(child)
        elif isinstance(item, (list, tuple, set)):
            for child in item:
                walk(child)

    walk(value)
    return sorted(found)


def collect_strings(value: object) -> list[str]:
    """递归收集结构化结果中的字符串值，用作检索关键词（去重、保序）。"""
    found: list[str] = []
    seen: set[str] = set()

    def walk(item: object) -> None:
        if hasattr(item, "model_dump"):
            walk(item.model_dump(mode="json"))  # type: ignore[union-attr]
        elif isinstance(item, str):
            text = item.strip()
            if len(text) >= 2 and text not in seen:
                seen.add(text)
                found.append(text)
        elif isinstance(item, dict):
            for child in item.values():
                walk(child)
        elif isinstance(item, (list, tuple, set)):
            for child in item:
                walk(child)

    walk(value)
    return found
