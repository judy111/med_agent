import json

from med_agent.config import PACKAGE_DIR
from med_agent.schemas.dialogue import parse_dialogue
from med_agent.schemas.emr import EMRExtraction
from med_agent.templates import render_emr
from med_agent.validation.engine import get_rule_validator

EVAL_DIR = PACKAGE_DIR / "data" / "eval"


def test_eval_set_has_30_cases_and_all_gold_records_validate():
    manifest = json.loads((EVAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 30
    assert sum(1 for item in manifest if item.get("hard")) == 6
    validator = get_rule_validator()
    for item in manifest:
        dialogue = parse_dialogue(
            (EVAL_DIR / item["dialogue"]).read_text(encoding="utf-8")
        )
        gold = EMRExtraction.model_validate_json(
            (EVAL_DIR / item["gold"]).read_text(encoding="utf-8")
        )
        report = validator.validate(dialogue, gold, render_emr(gold))
        assert report.verdict == "pass", (item["id"], report.issues)
