"""指南语料入库：Markdown 前端元数据 + 按章节切块。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..schemas.rag import GuidelineChunk

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_RECOMMENDATION_RE = re.compile(r"[（(]\s*([ⅠⅡⅢⅣIVivab]+[a-zA-Z]?)\s*[，,]\s*([A-C])\s*[）)]")
_MAX_CHARS = 700
_OVERLAP = 80


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    metadata: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip().strip('"').strip("'")
    return metadata, text[match.end() :]


def _split_blocks(body: str) -> list[str]:
    """按空行切段；表格连续行作为一个整体。"""
    blocks: list[str] = []
    current: list[str] = []
    in_table = False
    for line in body.splitlines():
        is_table = line.strip().startswith("|")
        if not line.strip():
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            in_table = False
            continue
        if in_table and not is_table and current:
            blocks.append("\n".join(current).strip())
            current = []
        current.append(line.rstrip())
        in_table = is_table
    if current:
        blocks.append("\n".join(current).strip())
    return [block for block in blocks if block]


def _chunk_text(header: str, body: str) -> list[str]:
    blocks = _split_blocks(body)
    if not blocks:
        return []
    chunks: list[str] = []
    buffer = ""
    for block in blocks:
        candidate = f"{buffer}\n\n{block}".strip() if buffer else block
        if len(candidate) <= _MAX_CHARS:
            buffer = candidate
            continue
        if buffer:
            chunks.append(f"{header}\n{buffer}".strip())
            # 段落重叠，保留上一段末尾，帮助跨段检索。
            tail = buffer[-_OVERLAP:]
            buffer = f"{tail}\n\n{block}".strip()
        else:
            # 单个超长段落直接硬切。
            for start in range(0, len(block), _MAX_CHARS - _OVERLAP):
                chunks.append(f"{header}\n{block[start : start + _MAX_CHARS]}".strip())
            buffer = ""
    if buffer:
        chunks.append(f"{header}\n{buffer}".strip())
    return chunks


def _extract_recommendation(text: str) -> tuple[str | None, str | None]:
    match = _RECOMMENDATION_RE.search(text)
    if not match:
        return None, None
    return match.group(1), match.group(2)


def parse_markdown(path: Path) -> list[GuidelineChunk]:
    raw = path.read_text(encoding="utf-8")
    metadata, body = parse_frontmatter(raw)
    guideline = metadata.get("guideline") or path.stem
    year_raw = metadata.get("year")
    year = int(year_raw) if year_raw and year_raw.isdigit() else None
    source_url = metadata.get("source_url")
    society = metadata.get("society")
    page = metadata.get("page")
    guideline_family = metadata.get("guideline_family")

    chunks: list[GuidelineChunk] = []
    heading_path: list[str] = []
    section_body: list[str] = []
    counter = 0

    def flush() -> None:
        nonlocal counter
        if not section_body:
            return
        body_text = "\n".join(section_body).strip()
        if not body_text:
            return
        year_suffix = f"（{year}）" if year and str(year) not in guideline else ""
        header = " / ".join([f"《{guideline}》{year_suffix}", *heading_path])
        for part in _chunk_text(header, body_text):
            rec_class, evidence_level = _extract_recommendation(part)
            counter += 1
            chunks.append(
                GuidelineChunk(
                    chunk_id=f"{path.stem}-{counter:03d}",
                    text=part,
                    guideline=guideline,
                    guideline_family=guideline_family,
                    year=year,
                    society=society,
                    section=" / ".join(heading_path) or None,
                    page=page,
                    source_url=source_url,
                    recommendation_class=rec_class,
                    evidence_level=evidence_level,
                )
            )

    for line in body.splitlines():
        if line.startswith("## "):
            flush()
            heading_path = [line[3:].strip()]
            section_body = []
        elif line.startswith("### "):
            flush()
            heading_path = [*heading_path[:1], line[4:].strip()]
            section_body = []
        else:
            section_body.append(line)
    flush()
    return chunks


def load_chunks(directory: Path) -> list[GuidelineChunk]:
    if not directory.exists():
        return []
    chunks: list[GuidelineChunk] = []
    for path in sorted(directory.glob("*.md")):
        if path.name.startswith("_") or path.name.upper() == "README.MD":
            continue
        chunks.extend(parse_markdown(path))
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            chunks.append(GuidelineChunk.model_validate(json.loads(line)))
    return chunks
