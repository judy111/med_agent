from io import BytesIO

from docx import Document

from med_agent.export import markdown_to_docx
from med_agent.templates import render_emr


def test_template_renders_all_sections_and_meds(sample_extraction):
    record = render_emr(sample_extraction)
    for section in ["主诉", "现病史", "既往史", "个人史", "家族史", "体格检查", "辅助检查"]:
        assert f"## {section}" in record
    assert "- 血压：156/94 mmHg" in record
    assert "- 心率：80 次/分" in record
    assert "| 阿司匹林肠溶片 | 100mg | qd | 口服 | — |" in record
    assert "【待医生填写】" in record


def test_docx_export_is_valid_docx(sample_extraction):
    record = render_emr(sample_extraction)
    buffer = markdown_to_docx(record)
    data = buffer.getvalue()
    assert len(data) > 10_000
    document = Document(BytesIO(data))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "心血管内科门诊病历" in text
    assert "AI 辅助病历草稿" in text
