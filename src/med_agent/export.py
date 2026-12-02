"""把模板渲染出的 Markdown 病历导出为 DOCX。

MVP 用 python-docx 做轻量转换；生产环境可替换为医院 DOCX 模板 +
docxtpl 占位符渲染，接口保持不变。
"""

from __future__ import annotations

import re
from io import BytesIO

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


def _set_east_asia_font(style, font_name: str) -> None:
    style.font.name = font_name
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), font_name)


def _configure_styles(doc: Document) -> None:
    _set_east_asia_font(doc.styles["Normal"], "宋体")
    doc.styles["Normal"].font.size = Pt(10.5)
    for style_name in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        try:
            _set_east_asia_font(doc.styles[style_name], "黑体")
        except KeyError:
            continue


def _add_inline_runs(paragraph, text: str) -> None:
    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        else:
            paragraph.add_run(part.replace("`", ""))


def _is_separator_row(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", cell.strip()) for cell in cells if cell.strip()) and bool(cells)


def _add_table(doc: Document, table_lines: list[str]) -> None:
    rows = []
    for line in table_lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if _is_separator_row(cells):
            continue
        rows.append(cells)
    if not rows:
        return
    column_count = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=column_count)
    table.style = "Table Grid"
    for row_index, row in enumerate(rows):
        for col_index in range(column_count):
            value = row[col_index] if col_index < len(row) else ""
            cell = table.cell(row_index, col_index)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            _add_inline_runs(paragraph, value.replace("**", ""))
            if row_index == 0:
                for run in paragraph.runs:
                    run.bold = True
    doc.add_paragraph("")


def markdown_to_docx(markdown: str) -> BytesIO:
    doc = Document()
    _configure_styles(doc)

    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        if stripped.startswith("|"):
            table_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            _add_table(doc, table_lines)
            continue

        if stripped.startswith("# "):
            heading = doc.add_heading(level=0)
            _add_inline_runs(heading, stripped[2:].strip())
        elif stripped.startswith("## "):
            heading = doc.add_heading(level=1)
            _add_inline_runs(heading, stripped[3:].strip())
        elif stripped.startswith("### "):
            heading = doc.add_heading(level=2)
            _add_inline_runs(heading, stripped[4:].strip())
        elif stripped.startswith("> "):
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Pt(12)
            run = paragraph.add_run(stripped[2:].strip())
            run.italic = True
            run.font.color.rgb = RGBColor(0x59, 0x63, 0x73)
        elif stripped.startswith("- "):
            paragraph = doc.add_paragraph(style="List Bullet")
            _add_inline_runs(paragraph, stripped[2:].strip())
        elif stripped == "---":
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run("—" * 24)
            run.font.color.rgb = RGBColor(0x9C, 0xA3, 0xAF)
        else:
            paragraph = doc.add_paragraph()
            _add_inline_runs(paragraph, stripped)
        index += 1

    section = doc.sections[0]
    footer = section.footer.paragraphs[0]
    footer.text = "AI 辅助病历草稿 · 须经接诊医生审核"
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in footer.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer
