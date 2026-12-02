"""把指南 PDF 转成可检索的 JSONL 分块。

示例：
    uv sync --extra pdf
    uv run python scripts/ingest_guidelines.py data/guidelines/raw/hypertension.pdf \
      --title "中国高血压防治指南（2024年修订版）" --year 2024 \
      --society "中国高血压联盟" --source-url "https://..."

之后重启服务即可加载。
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from med_agent.config import get_settings
from med_agent.schemas.rag import GuidelineChunk

_RECOMMENDATION_RE = re.compile(
    r"[（(]\s*([ⅠⅡⅢⅣIVivab]+[a-zA-Z]?)\s*[，,]\s*([A-C])\s*[）)]"
)
_MAX_CHARS = 700


def _split_text(text: str, header: str) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        return []
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        candidate = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
        if len(candidate) <= _MAX_CHARS:
            buffer = candidate
            continue
        if buffer:
            chunks.append(f"{header}\n{buffer}".strip())
        while len(paragraph) > _MAX_CHARS:
            chunks.append(f"{header}\n{paragraph[:_MAX_CHARS]}".strip())
            paragraph = paragraph[_MAX_CHARS:]
        buffer = paragraph
    if buffer:
        chunks.append(f"{header}\n{buffer}".strip())
    return chunks


def ingest(
    pdf_path: Path,
    title: str,
    year: int | None,
    society: str | None,
    source_url: str | None,
    out_dir: Path,
    force: bool,
    family: str | None = None,
) -> Path:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - 可选依赖
        raise SystemExit("需要 PyMuPDF：请先运行 `uv sync --extra pdf`") from exc

    document = fitz.open(pdf_path)
    digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
    slug = f"guideline_{year or 'na'}_{digest}"
    output_path = out_dir / f"{slug}.jsonl"
    if output_path.exists() and not force:
        raise SystemExit(f"输出已存在：{output_path}（加 --force 覆盖）")

    chunks: list[GuidelineChunk] = []
    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text").strip()
        if not text:
            continue
        header = f"《{title}》{f'（{year}）' if year else ''} / 第{page_number}页"
        for part in _split_text(text, header):
            match = _RECOMMENDATION_RE.search(part)
            chunks.append(
                GuidelineChunk(
                    chunk_id=f"{slug}-{len(chunks) + 1:04d}",
                    text=part,
                    guideline=title,
                    guideline_family=family,
                    year=year,
                    society=society,
                    section=f"第{page_number}页",
                    page=str(page_number),
                    source_url=source_url,
                    recommendation_class=match.group(1) if match else None,
                    evidence_level=match.group(2) if match else None,
                )
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="把指南 PDF 入库为 JSONL")
    parser.add_argument("pdf", type=Path, help="指南 PDF 路径")
    parser.add_argument("--title", required=True, help="指南名称")
    parser.add_argument("--year", type=int, default=None, help="发布年份")
    parser.add_argument("--society", default=None, help="制定机构")
    parser.add_argument("--source-url", default=None, help="来源链接")
    parser.add_argument(
        "--family",
        default=None,
        help="指南家族，如“高血压”“血脂管理”，用于最新版本过滤",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="输出目录（默认使用应用指南目录）",
    )
    parser.add_argument("--force", action="store_true", help="覆盖已有文件")
    args = parser.parse_args()

    settings = get_settings()
    out_dir = args.out_dir or settings.guideline_dir
    output = ingest(
        pdf_path=args.pdf,
        title=args.title,
        year=args.year,
        society=args.society,
        source_url=args.source_url,
        out_dir=out_dir,
        force=args.force,
        family=args.family,
    )
    count = sum(1 for line in output.read_text(encoding="utf-8").splitlines() if line.strip())
    print(f"已写入 {count} 个分块：{output}")


if __name__ == "__main__":
    main()
