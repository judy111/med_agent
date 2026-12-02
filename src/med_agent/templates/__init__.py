from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..schemas.emr import EMRExtraction

TEMPLATE_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def get_template_env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(enabled_extensions=("html", "xml")),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_emr(extraction: EMRExtraction, generated_at: datetime | None = None) -> str:
    generated_at = generated_at or datetime.now().astimezone()
    template = get_template_env().get_template("emr_outpatient.md.j2")
    return template.render(
        e=extraction,
        generated_at=generated_at.strftime("%Y-%m-%d %H:%M"),
    ).strip()
