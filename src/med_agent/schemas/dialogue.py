"""医患对话的数据结构与解析。"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

Speaker = Literal["医生", "患者", "家属", "未知"]

_SPEAKER_RE = re.compile(
    r"^\s*(?P<speaker>医生|医师|患者|病人|家属|doctor|patient|family)\s*[:：]\s*(?P<text>.*)$",
    re.IGNORECASE,
)
_SPEAKER_MAP = {
    "医生": "医生",
    "医师": "医生",
    "doctor": "医生",
    "患者": "患者",
    "病人": "患者",
    "patient": "患者",
    "家属": "家属",
    "family": "家属",
}


class DialogueTurn(BaseModel):
    turn: int = Field(description="第几轮对话，从 1 开始")
    speaker: Speaker = "未知"
    text: str

    def as_line(self) -> str:
        return f"[{self.turn}] {self.speaker}：{self.text}"


class Dialogue(BaseModel):
    raw_text: str
    turns: list[DialogueTurn] = Field(default_factory=list)

    def plain_text(self) -> str:
        """仅对话正文，用于证据匹配。"""
        return "\n".join(turn.text for turn in self.turns)

    def factual_text(self) -> str:
        """用于规则核对的事实性文本。

        医生提问（以问号/“吗”“呢”结尾）可能提到疾病或药物名称，但不代表
        患者事实，必须排除，避免把“以前有高血压、糖尿病吗？”误判为肯定陈述。
        """
        selected: list[str] = []
        for turn in self.turns:
            if turn.speaker in {"患者", "家属"}:
                selected.append(turn.text)
                continue
            if turn.speaker == "医生":
                stripped = turn.text.strip()
                if re.search(r"[？?]\s*$", stripped) or stripped.endswith(("吗", "呢")):
                    continue
                selected.append(turn.text)
        return "\n".join(selected)

    def render_with_turns(self) -> str:
        """带轮次和说话人的文本，用于送模型。"""
        return "\n".join(turn.as_line() for turn in self.turns)

    def turn_text(self, turn_no: int) -> str | None:
        for turn in self.turns:
            if turn.turn == turn_no:
                return turn.text
        return None


def parse_dialogue(raw_text: str) -> Dialogue:
    """解析粘贴的对话文本。

    支持 ``医生：...`` / ``患者：...`` 形式；没有说话人标签时按行拆成轮次，
    交给下游模型自行理解。
    """
    raw_text = (raw_text or "").strip()
    if not raw_text:
        return Dialogue(raw_text="", turns=[])

    turns: list[DialogueTurn] = []
    current_speaker: Speaker | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        if current_lines:
            text = "\n".join(current_lines).strip()
            if text:
                turns.append(
                    DialogueTurn(
                        turn=len(turns) + 1,
                        speaker=current_speaker or "未知",
                        text=text,
                    )
                )
            current_lines = []

    for line in raw_text.splitlines():
        match = _SPEAKER_RE.match(line)
        if match:
            flush()
            current_speaker = _SPEAKER_MAP.get(match.group("speaker").lower(), "未知")  # type: ignore[assignment]
            current_lines = [match.group("text").strip()]
        else:
            # 没有标记的行作为上一轮的续行；如果第一行就没有标记，则单独成轮。
            if current_speaker is None and not turns:
                current_speaker = "未知"
            current_lines.append(line.strip())
    flush()

    return Dialogue(raw_text=raw_text, turns=turns)
