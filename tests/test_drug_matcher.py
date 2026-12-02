from med_agent.schemas.emr import Medication
from med_agent.validation.drug_matcher import get_drug_lexicon


def test_medication_supported_by_dialogue():
    lexicon = get_drug_lexicon()
    med = Medication(
        name="阿司匹林",
        dose="100mg",
        frequency="qd",
        route="口服",
    )
    issues = lexicon.check_medication(
        med,
        "还在吃阿司匹林肠溶片100毫克，每天一次。",
        "past_history.medications[0]",
    )
    assert issues == []


def test_drug_not_in_dialogue_is_critical():
    lexicon = get_drug_lexicon()
    med = Medication(name="替格瑞洛", dose="90mg", frequency="bid")
    issues = lexicon.check_medication(med, "患者在吃阿司匹林。", "past_history.medications[0]")
    assert any(issue.severity == "critical" and issue.type == "drug_not_in_source" for issue in issues)


def test_dose_not_in_dialogue_is_major():
    lexicon = get_drug_lexicon()
    med = Medication(name="阿司匹林", dose="200mg", frequency="qd")
    issues = lexicon.check_medication(
        med,
        "还在吃阿司匹林肠溶片100毫克，每天一次。",
        "past_history.medications[0]",
    )
    assert any(issue.type == "dose_not_in_source" for issue in issues)


def test_stopped_drug_is_negation_conflict():
    lexicon = get_drug_lexicon()
    med = Medication(name="阿司匹林", dose=None, frequency=None)
    issues = lexicon.check_medication(
        med,
        "阿司匹林已经停了，现在吃氯吡格雷。",
        "past_history.medications[0]",
    )
    assert any(issue.severity == "critical" and issue.type == "negation_conflict" for issue in issues)


def test_record_scan_catches_hallucinated_drug():
    lexicon = get_drug_lexicon()
    findings = lexicon.scan_record_drugs(
        "患者目前服用华法林3mg每晚一次。",
        "患者在吃阿司匹林。",
    )
    assert any(finding.generic == "华法林" for finding in findings)
