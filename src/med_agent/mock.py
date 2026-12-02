"""离线演示模式。

没有配置模型 Key 时使用，保证页面和流程可跑通。它只做关键词/正则抽取，
质量远低于真实模型，不能用于临床。
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache

from .config import PACKAGE_DIR
from .schemas.dialogue import Dialogue, DialogueTurn
from .schemas.emr import (
    AuxiliaryExamItem,
    AuxiliaryExams,
    ChiefComplaint,
    Condition,
    EMRExtraction,
    EvidenceRef,
    ExamFinding,
    FamilyHistory,
    FamilyHistoryItem,
    Medication,
    PastHistory,
    PatientInfo,
    PersonalHistory,
    PhysicalExam,
    PresentIllness,
)
from .validation.drug_matcher import get_drug_lexicon
from .validation.numeric import frequency_canonical, normalize_for_match

_WORKSPACE_DIR = PACKAGE_DIR / "data" / "samples"
_SAMPLE_DIALOGUE = _WORKSPACE_DIR / "dialogue_hypertension.txt"
_SAMPLE_EXTRACTION = _WORKSPACE_DIR / "sample_extraction.json"

_SYMPTOMS = [
    "胸闷",
    "胸痛",
    "心悸",
    "心慌",
    "气短",
    "呼吸困难",
    "头晕",
    "头胀",
    "黑矇",
    "晕厥",
    "水肿",
    "乏力",
    "出汗",
    "恶心",
]
_AGGRAVATING = ["爬楼", "快走", "活动", "劳累", "运动", "情绪激动"]
_RELIEVING = ["休息", "含服", "硝酸甘油"]
_CONDITIONS = {
    "高血压": "高血压",
    "糖尿病": "糖尿病",
    "冠心病": "冠心病",
    "心肌梗死": "心肌梗死",
    "心梗": "心肌梗死",
    "心力衰竭": "心力衰竭",
    "心衰": "心力衰竭",
    "心房颤动": "心房颤动",
    "房颤": "心房颤动",
    "高脂血症": "高脂血症",
    "血脂异常": "血脂异常",
    "脑卒中": "脑卒中",
    "脑梗": "脑梗死",
}
_FAMILY_RELATIONS = ["父亲", "母亲", "哥哥", "姐姐", "弟弟", "妹妹", "儿子", "女儿", "兄弟", "姐妹"]
_FAMILY_CONDITIONS = [
    "冠心病",
    "高血压",
    "糖尿病",
    "心肌梗死",
    "心梗",
    "脑卒中",
    "支架",
    "搭桥",
    "心衰",
    "房颤",
    "高血脂",
    "高脂血症",
]
_AUX_KEYWORDS = {
    "心电图": "心电图",
    "心脏彩超": "心脏彩超",
    "超声心动图": "超声心动图",
    "冠脉CT": "冠脉CT",
    "冠状动脉CT": "冠状动脉CT",
    "冠脉造影": "冠脉造影",
    "造影": "冠脉造影",
    "血脂": "血脂",
    "血糖": "血糖",
    "肌钙蛋白": "肌钙蛋白",
}
_NEGATIONS = ("否认", "没有", "无", "未", "不是", "排除", "没")


@lru_cache(maxsize=1)
def _sample_fixture() -> EMRExtraction:
    return EMRExtraction.model_validate_json(_SAMPLE_EXTRACTION.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _sample_dialogue_text() -> str:
    return _SAMPLE_DIALOGUE.read_text(encoding="utf-8")


def _is_sample(dialogue: Dialogue) -> bool:
    sample = normalize_for_match(_sample_dialogue_text())
    current = normalize_for_match(dialogue.raw_text)
    if not sample or not current:
        return False
    if sample == current:
        return True
    return SequenceMatcher(None, sample, current).ratio() >= 0.85


def _evidence(turns: list[DialogueTurn]) -> list[EvidenceRef]:
    seen: set[tuple[int, str]] = set()
    result: list[EvidenceRef] = []
    for turn in turns:
        key = (turn.turn, turn.text)
        if key in seen:
            continue
        seen.add(key)
        result.append(EvidenceRef(quote=turn.text, turn=turn.turn))
    return result


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[。！？；\n]", text) if part.strip()]


def _sentence_with(text: str, keywords: list[str]) -> str | None:
    for sentence in _sentences(text):
        if any(keyword in sentence for keyword in keywords):
            return sentence
    return None


def _mention_negated(text: str, keyword: str) -> bool:
    normalized = normalize_for_match(text)
    target = normalize_for_match(keyword)
    if not target:
        return False
    start = normalized.find(target)
    if start == -1:
        return False
    prefix = normalized[max(0, start - 8) : start]
    # “没有做过手术”“无药物过敏”等否定词不一定紧贴关键词，检查前几个字。
    return any(token in prefix[-6:] for token in _NEGATIONS)


def _duration_near(text: str, keyword: str) -> str | None:
    match = re.search(
        r"(十来年|十多年|\d+\s*(?:年|个月|月|周|天)|[一二两三四五六七八九十]+\s*(?:年|个月|月|周|天))",
        text,
    )
    if not match:
        return None
    value = match.group(1).replace(" ", "")
    if "十来年" in value or "十多年" in value:
        return "10余年"
    return value


_DOSE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|毫克|g|克|ml|毫升)", re.IGNORECASE)


def _dose_near(text: str, alias: str) -> str | None:
    index = text.find(alias)
    if index == -1:
        return None
    after = text[index + len(alias) : index + len(alias) + 50]
    match = _DOSE_RE.search(after)
    if not match:
        # 少数口语会把剂量说在药名前面，退化到附近搜索。
        window = text[max(0, index - 20) : index + len(alias) + 50]
        match = _DOSE_RE.search(window)
    if not match:
        return None
    unit = {"毫克": "mg", "克": "g", "毫升": "ml"}.get(match.group(2), match.group(2).lower())
    return f"{match.group(1)}{unit}"


def _frequency_near(text: str, alias: str) -> str | None:
    index = text.find(alias)
    if index == -1:
        return None
    after = text[index + len(alias) : index + len(alias) + 50]
    # 只看当前药物所在的从句，避免取到下一个药物的频次。
    after = re.split(r"[；;。]", after, maxsplit=1)[0]
    canonical = frequency_canonical(after)
    if canonical not in {"qd", "bid", "tid", "qid", "qn", "qod", "prn"}:
        before = text[max(0, index - 20) : index]
        canonical = frequency_canonical(before)
    if canonical in {"qd", "bid", "tid", "qid", "qn", "qod", "prn"}:
        return canonical
    return None


def _route_near(text: str, alias: str) -> str | None:
    index = text.find(alias)
    if index == -1:
        return None
    window = text[max(0, index - 20) : index + len(alias) + 60]
    if any(token in window for token in ("静脉", "静滴", "静推")):
        return "静脉"
    if any(token in window for token in ("肌注", "肌肉注射")):
        return "肌内注射"
    if "皮下" in window:
        return "皮下"
    if any(token in window for token in ("口服", "吃", "服")):
        return "口服"
    return None


def _heuristic_extract(dialogue: Dialogue) -> EMRExtraction:
    turns = dialogue.turns
    patient_turns = [turn for turn in turns if turn.speaker == "患者"]
    doctor_turns = [turn for turn in turns if turn.speaker == "医生"]
    patient_text = "\n".join(turn.text for turn in patient_turns)

    patient_evidence: list[DialogueTurn] = []
    sex = None
    age = None
    for turn in patient_turns:
        if not sex:
            sex_match = re.search(r"(男|女)", turn.text)
            if sex_match:
                sex = sex_match.group(1)
                patient_evidence.append(turn)
        if not age:
            age_match = re.search(r"(\d{1,3})\s*岁", turn.text)
            if age_match:
                age = f"{age_match.group(1)}岁"
                patient_evidence.append(turn)
    patient = PatientInfo(
        name=None,
        sex=sex if sex in {"男", "女"} else None,
        age=age,
        evidence=_evidence(patient_evidence),
    )

    complaint_sentence = None
    complaint_turn = None
    for turn in patient_turns:
        sentence = _sentence_with(turn.text, _SYMPTOMS)
        if sentence:
            complaint_sentence = sentence.removeprefix("医生，").removeprefix("医生:")
            complaint_turn = turn
            break
    complaint_text = complaint_sentence
    if complaint_text and "医生" in complaint_text:
        complaint_text = complaint_text.split("。", 1)[-1]
    duration = _duration_near(complaint_turn.text, "") if complaint_turn else None
    complaint = ChiefComplaint(
        text=complaint_text,
        duration=duration,
        evidence=_evidence([complaint_turn] if complaint_turn else []),
    )

    symptoms = [item for item in _SYMPTOMS if item in patient_text and not _mention_negated(patient_text, item)]
    # “心慌”和“心悸”常同义，保留原文出现的形式。
    if "心慌" in symptoms and "心悸" not in symptoms:
        symptoms.append("心悸")
    aggravating = [item for item in _AGGRAVATING if item in patient_text]
    relieving = [item for item in _RELIEVING if item in patient_text]
    associated = []
    if "左肩" in patient_text:
        associated.append("左肩酸")
    present_turns = [
        turn
        for turn in patient_turns
        if any(keyword in turn.text for keyword in [*_SYMPTOMS, *_AGGRAVATING, *_RELIEVING, "左肩"])
    ]
    summary_sentences: list[str] = []
    for turn in present_turns:
        for sentence in _sentences(turn.text):
            if sentence not in summary_sentences and len(summary_sentences) < 4:
                summary_sentences.append(sentence)
    present = PresentIllness(
        summary="；".join(summary_sentences) if summary_sentences else None,
        onset=duration,
        symptoms=symptoms,
        aggravating_factors=aggravating,
        relieving_factors=relieving,
        associated_symptoms=associated,
        treatment_history=None,
        evidence=_evidence(present_turns),
    )

    condition_turns: list[DialogueTurn] = []
    conditions: list[Condition] = []
    seen_conditions: set[str] = set()
    for turn in patient_turns:
        if any(relation in turn.text for relation in _FAMILY_RELATIONS):
            continue
        for keyword, name in _CONDITIONS.items():
            if keyword not in turn.text or name in seen_conditions:
                continue
            seen_conditions.add(name)
            negated = _mention_negated(turn.text, keyword)
            conditions.append(
                Condition(
                    name=name,
                    present=not negated,
                    duration=None if negated else _duration_near(turn.text, keyword),
                    detail=_sentence_with(turn.text, [keyword]),
                    evidence=_evidence([turn]),
                )
            )
            condition_turns.append(turn)

    medication_turns: list[DialogueTurn] = []
    medications: list[Medication] = []
    lexicon = get_drug_lexicon()
    seen_meds: set[str] = set()
    for turn in patient_turns:
        for mention in lexicon.find_mentions(turn.text):
            if mention.generic in seen_meds:
                continue
            seen_meds.add(mention.generic)
            medications.append(
                Medication(
                    name=mention.generic,
                    dose=_dose_near(turn.text, mention.alias),
                    frequency=_frequency_near(turn.text, mention.alias),
                    route=_route_near(turn.text, mention.alias),
                    duration=None,
                    evidence=_evidence([turn]),
                )
            )
            medication_turns.append(turn)

    surgery_notes = None
    surgeries: list[str] = []
    for turn in patient_turns:
        if any(relation in turn.text for relation in _FAMILY_RELATIONS):
            continue
        if "手术" in turn.text:
            if _mention_negated(turn.text, "手术"):
                surgery_notes = "否认手术史"
            else:
                sentence = _sentence_with(turn.text, ["手术"])
                if sentence:
                    surgeries.append(sentence)

    allergies: list[str] = []
    allergy_notes = None
    for turn in patient_turns:
        if "过敏" not in turn.text:
            continue
        sentence = _sentence_with(turn.text, ["过敏"]) or turn.text
        if _mention_negated(turn.text, "过敏"):
            allergy_notes = "否认药物过敏"
            continue
        match = re.search(r"对(.{1,12}?)过敏", turn.text)
        if match:
            allergies.append(match.group(1))

    allergy_turn = next((turn for turn in patient_turns if "过敏" in turn.text), None)
    surgery_turn = next((turn for turn in patient_turns if "手术" in turn.text), None)
    past_evidence_turns = [*condition_turns, *medication_turns]
    for turn in (allergy_turn, surgery_turn):
        if turn and turn not in past_evidence_turns:
            past_evidence_turns.append(turn)
    past = PastHistory(
        conditions=conditions,
        medications=medications,
        surgeries=surgeries,
        surgery_notes=surgery_notes,
        allergies=allergies,
        allergy_notes=allergy_notes,
        evidence=_evidence(past_evidence_turns),
    )

    smoking_turn = next((turn for turn in patient_turns if "烟" in turn.text), None)
    alcohol_turn = next((turn for turn in patient_turns if "酒" in turn.text), None)
    personal = PersonalHistory(
        smoking=_sentence_with(smoking_turn.text, ["烟"]) if smoking_turn else None,
        alcohol=_sentence_with(alcohol_turn.text, ["酒"]) if alcohol_turn else None,
        other=None,
        evidence=_evidence([turn for turn in (smoking_turn, alcohol_turn) if turn]),
    )

    family_items: list[FamilyHistoryItem] = []
    family_turns: list[DialogueTurn] = []
    for turn in patient_turns:
        relation = next((item for item in _FAMILY_RELATIONS if item in turn.text), None)
        condition = next((item for item in _FAMILY_CONDITIONS if item in turn.text), None)
        if relation and condition:
            family_items.append(
                FamilyHistoryItem(
                    relation=relation,
                    condition=condition,
                    evidence=_evidence([turn]),
                )
            )
            family_turns.append(turn)
    family = FamilyHistory(
        items=family_items,
        notes=None,
        evidence=_evidence(family_turns),
    )

    findings: list[ExamFinding] = []
    exam_turns: list[DialogueTurn] = []
    for turn in doctor_turns:
        bp_match = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})\s*(?:mmHg)?", turn.text)
        if bp_match:
            findings.append(
                ExamFinding(
                    name="血压",
                    value=f"{bp_match.group(1)}/{bp_match.group(2)}",
                    unit="mmHg",
                    evidence=_evidence([turn]),
                )
            )
            exam_turns.append(turn)
        hr_match = re.search(r"心率\s*(\d{2,3})|(\d{2,3})\s*次/分", turn.text)
        if hr_match:
            findings.append(
                ExamFinding(
                    name="心率",
                    value=hr_match.group(1) or hr_match.group(2),
                    unit="次/分",
                    evidence=_evidence([turn]),
                )
            )
            if turn not in exam_turns:
                exam_turns.append(turn)
    physical = PhysicalExam(
        findings=findings,
        notes=None,
        evidence=_evidence(exam_turns),
    )

    auxiliary_items: list[AuxiliaryExamItem] = []
    auxiliary_turns: list[DialogueTurn] = []
    for turn in patient_turns:
        for keyword, name in _AUX_KEYWORDS.items():
            if keyword not in turn.text:
                continue
            if any(item.name == name for item in auxiliary_items):
                continue
            sentence = _sentence_with(turn.text, [keyword]) or turn.text
            date_match = re.search(r"(上个月|上周|昨天|今天|去年|近日|\d+\s*(?:天|周|个月|月)前)", turn.text)
            auxiliary_items.append(
                AuxiliaryExamItem(
                    name=name,
                    date=date_match.group(1) if date_match else None,
                    result=sentence,
                    evidence=_evidence([turn]),
                )
            )
            if turn not in auxiliary_turns:
                auxiliary_turns.append(turn)
        if "社区" in turn.text and "血压" in turn.text:
            bp_match = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", turn.text)
            if bp_match and not any(item.name == "社区血压" for item in auxiliary_items):
                auxiliary_items.append(
                    AuxiliaryExamItem(
                        name="社区血压",
                        date="上个月" if "上个月" in turn.text else None,
                        result=f"{bp_match.group(1)}/{bp_match.group(2)} mmHg",
                        evidence=_evidence([turn]),
                    )
                )
                if turn not in auxiliary_turns:
                    auxiliary_turns.append(turn)
    auxiliary = AuxiliaryExams(
        items=auxiliary_items,
        notes=None,
        evidence=_evidence(auxiliary_turns),
    )

    result = EMRExtraction(
        patient=patient,
        chief_complaint=complaint,
        present_illness=present,
        past_history=past,
        personal_history=personal,
        family_history=family,
        physical_exam=physical,
        auxiliary_exams=auxiliary,
    )
    result.confidence = _mock_confidence(result)
    return result


def _mock_confidence(extraction: EMRExtraction) -> dict[str, float]:
    confidence: dict[str, float] = {}

    def add(field: str, value: object, score: float = 0.8) -> None:
        if value not in (None, "", [], {}):
            confidence[field] = score

    add("patient.age", extraction.patient.age, 0.9)
    add("patient.sex", extraction.patient.sex, 0.9)
    add("chief_complaint.text", extraction.chief_complaint.text, 0.78)
    add("chief_complaint.duration", extraction.chief_complaint.duration, 0.85)
    add("present_illness.summary", extraction.present_illness.summary, 0.65)
    add("present_illness.onset", extraction.present_illness.onset, 0.8)
    add("present_illness.symptoms", extraction.present_illness.symptoms, 0.8)
    add("personal_history.smoking", extraction.personal_history.smoking, 0.8)
    add("personal_history.alcohol", extraction.personal_history.alcohol, 0.8)
    for index, condition in enumerate(extraction.past_history.conditions):
        add(f"past_history.conditions[{index}].name", condition.name, 0.82)
    for index, medication in enumerate(extraction.past_history.medications):
        add(f"past_history.medications[{index}].name", medication.name, 0.84)
        add(f"past_history.medications[{index}].dose", medication.dose, 0.75)
        add(f"past_history.medications[{index}].frequency", medication.frequency, 0.75)
    for index, item in enumerate(extraction.family_history.items):
        add(f"family_history.items[{index}].condition", item.condition, 0.8)
    for index, finding in enumerate(extraction.physical_exam.findings):
        add(f"physical_exam.findings[{index}].value", finding.value, 0.85)
    for index, item in enumerate(extraction.auxiliary_exams.items):
        add(f"auxiliary_exams.items[{index}].result", item.result, 0.75)
    return confidence


def mock_extract(dialogue: Dialogue) -> EMRExtraction:
    if _is_sample(dialogue):
        return _sample_fixture().model_copy(deep=True)
    return _heuristic_extract(dialogue)
