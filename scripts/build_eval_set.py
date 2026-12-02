"""生成 30 条合成心血管对话 + 字段级 ground truth。

运行：uv run python scripts/build_eval_set.py
输出：
  src/med_agent/data/eval/dialogues/*.txt
  src/med_agent/data/eval/gold/*.json
  src/med_agent/data/eval/manifest.json
"""

from __future__ import annotations

import json
import sys

from med_agent.config import PACKAGE_DIR
from med_agent.schemas.emr import (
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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EVAL_DIR = PACKAGE_DIR / "data" / "eval"
VARIANTS = [
    {
        "age": 58,
        "sex": "男",
        "bp": "156/94",
        "hr": "80",
        "smoking": "吸烟20年，约半包/天",
        "allergy": None,
    },
    {
        "age": 63,
        "sex": "女",
        "bp": "148/88",
        "hr": "76",
        "smoking": "不吸烟",
        "allergy": None,
    },
    {
        "age": 71,
        "sex": "男",
        "bp": "162/96",
        "hr": "84",
        "smoking": "吸烟30年，每天1包",
        "allergy": "青霉素",
    },
    {
        "age": 49,
        "sex": "女",
        "bp": "136/84",
        "hr": "68",
        "smoking": "不吸烟",
        "allergy": None,
    },
    {
        "age": 66,
        "sex": "男",
        "bp": "150/90",
        "hr": "72",
        "smoking": "戒烟5年",
        "allergy": None,
    },
]

SCENARIOS = [
    {
        "key": "htn",
        "label": "高血压随访",
        "condition": ("高血压", "10年", "口服降压药治疗"),
        "denied": ["糖尿病", "冠心病"],
        "meds": [("氨氯地平", "5mg", "qd"), ("缬沙坦", "80mg", "qd")],
        "complaint": "我最近6个月经常头晕、头胀，劳累或者情绪激动的时候更明显，休息一会儿能好一点。",
        "complaint_hard": "我最近6个月老觉得脑袋发晕、头胀，累着或者生气的时候更明显，歇一会儿能缓过来。",
        "associated": "没有出汗，也没有晕厥。",
        "chief": "头晕、头胀6个月，劳累后加重",
        "duration": "6个月",
        "symptoms": ["头晕", "头胀"],
        "aggravating": ["劳累", "情绪激动"],
        "relieving": ["休息"],
        "summary": "患者6个月前出现头晕、头胀，多于劳累或情绪激动时加重，休息后可缓解；无出汗、晕厥。",
        "family": ("父亲", "高血压"),
        "aux": [("心电图", "窦性心律"), ("心脏彩超", "左室舒张功能减低")],
        "aux_sentence": "上个月做过心电图，提示窦性心律；心脏彩超提示左室舒张功能减低。",
        "surgery": None,
    },
    {
        "key": "cad",
        "label": "稳定性冠心病随访",
        "condition": ("冠心病", "5年", "规范二级预防"),
        "denied": ["高血压", "糖尿病"],
        "meds": [("阿司匹林", "100mg", "qd"), ("阿托伐他汀", "20mg", "qn"), ("美托洛尔", "25mg", "bid")],
        "complaint": "我最近1个月活动后胸闷、胸痛，爬楼或者快走的时候明显，休息几分钟能缓解。",
        "complaint_hard": "我最近1个月一活动就胸口发闷、发疼，爬楼或者快走的时候明显，歇几分钟能缓过来。",
        "associated": "没有出汗，也没有晕厥，胸痛一般几分钟就好了。",
        "chief": "活动后胸闷、胸痛1个月",
        "duration": "1个月",
        "symptoms": ["胸闷", "胸痛"],
        "aggravating": ["活动", "爬楼", "快走"],
        "relieving": ["休息"],
        "summary": "患者1个月前出现活动后胸闷、胸痛，多于爬楼、快走时发作，休息数分钟可缓解；无出汗、晕厥。",
        "family": ("父亲", "冠心病"),
        "aux": [("心电图", "ST段压低"), ("心脏彩超", "左室舒张功能减低")],
        "aux_sentence": "上个月做过心电图，提示ST段压低；心脏彩超提示左室舒张功能减低。",
        "surgery": None,
    },
    {
        "key": "af",
        "label": "心房颤动随访",
        "condition": ("心房颤动", "3年", "抗凝治疗"),
        "denied": ["高血压", "糖尿病"],
        "meds": [("利伐沙班", "20mg", "qd"), ("美托洛尔", "47.5mg", "qd")],
        "complaint": "我最近2周总是心慌、心悸，活动以后更明显，休息后稍微好一点。",
        "complaint_hard": "我最近2周心里老是发慌，活动以后更明显，歇一会儿能好点。",
        "associated": "没有晕厥，也没有胸痛。",
        "chief": "阵发心悸、心慌2周",
        "duration": "2周",
        "symptoms": ["心悸", "心慌"],
        "aggravating": ["活动"],
        "relieving": ["休息"],
        "summary": "患者2周前出现阵发心悸、心慌，活动后加重，休息后可稍缓解；无晕厥、胸痛。",
        "family": ("母亲", "房颤"),
        "aux": [("心电图", "心房颤动"), ("心脏彩超", "左房增大")],
        "aux_sentence": "上个月做过心电图，提示心房颤动；心脏彩超提示左房增大。",
        "surgery": None,
    },
    {
        "key": "hf",
        "label": "心力衰竭随访",
        "condition": ("心力衰竭", "2年", "规范心衰治疗"),
        "denied": ["高血压", "糖尿病"],
        "meds": [("沙库巴曲缬沙坦", "50mg", "bid"), ("呋塞米", "20mg", "qd"), ("螺内酯", "20mg", "qd")],
        "complaint": "我最近1个月气短、下肢水肿，活动后加重，休息后能减轻。",
        "complaint_hard": "我最近1个月喘不上气，腿也肿，活动后加重，歇着能轻点。",
        "associated": "没有胸痛，也没有晕厥。",
        "chief": "活动后气短、下肢水肿1个月",
        "duration": "1个月",
        "symptoms": ["气短", "水肿"],
        "aggravating": ["活动"],
        "relieving": ["休息"],
        "summary": "患者1个月前出现活动后气短、下肢水肿，休息后可减轻；无胸痛、晕厥。",
        "family": ("父亲", "心衰"),
        "aux": [("心脏彩超", "左室射血分数减低"), ("心电图", "窦性心律")],
        "aux_sentence": "上个月做过心脏彩超，提示左室射血分数减低；心电图提示窦性心律。",
        "surgery": None,
    },
    {
        "key": "lipids",
        "label": "血脂异常随访",
        "condition": ("高脂血症", "1年", "他汀治疗"),
        "denied": ["高血压", "糖尿病"],
        "meds": [("阿托伐他汀", "20mg", "qn"), ("依折麦布", "10mg", "qd")],
        "complaint": "我体检发现血脂升高1年，偶尔头晕，没有明显胸闷胸痛。",
        "complaint_hard": "我体检说血脂高1年了，偶尔头有点晕，胸口不闷也不疼。",
        "associated": "没有胸痛，也没有晕厥。",
        "chief": "血脂升高1年，偶尔头晕",
        "duration": "1年",
        "symptoms": ["头晕"],
        "aggravating": [],
        "relieving": [],
        "summary": "患者1年前体检发现血脂升高，偶有头晕，无明显胸闷、胸痛。",
        "family": ("父亲", "高血脂"),
        "aux": [("血脂", "LDL-C 3.8 mmol/L")],
        "aux_sentence": "上个月化验血脂，LDL-C 3.8 mmol/L。",
        "surgery": None,
    },
    {
        "key": "pci",
        "label": "PCI术后随访",
        "condition": ("冠心病", "2年", "PCI术后"),
        "denied": ["高血压", "糖尿病"],
        "meds": [("阿司匹林", "100mg", "qd"), ("氯吡格雷", "75mg", "qd"), ("阿托伐他汀", "20mg", "qn")],
        "complaint": "我去年做过支架，最近1个月又有点胸闷，快走的时候明显，休息后能缓解。",
        "complaint_hard": "我去年放了支架，最近1个月又有点胸口发闷，快走的时候明显，歇一会儿能缓过来。",
        "associated": "没有出汗，也没有晕厥，胸痛一般几分钟就好了。",
        "chief": "PCI术后1年，活动后胸闷1个月",
        "duration": "1个月",
        "symptoms": ["胸闷"],
        "aggravating": ["活动", "快走"],
        "relieving": ["休息"],
        "summary": "患者PCI术后1年，近1个月出现活动后胸闷，快走时明显，休息后可缓解；无出汗、晕厥。",
        "family": ("父亲", "冠心病"),
        "aux": [("冠脉造影", "支架通畅")],
        "aux_sentence": "上个月复查冠脉造影，提示支架通畅。",
        "surgery": "冠脉支架植入术",
    },
]

_FREQ_CN = {"qd": "每天一次", "bid": "每天两次", "qn": "每晚一次"}

_BRAND_NAMES = {
    "氨氯地平": "络活喜",
    "缬沙坦": "代文",
    "阿司匹林": "拜阿司匹灵",
    "阿托伐他汀": "立普妥",
    "美托洛尔": "倍他乐克",
    "利伐沙班": "拜瑞妥",
    "沙库巴曲缬沙坦": "诺欣妥",
    "呋塞米": "速尿",
    "螺内酯": "安体舒通",
    "依折麦布": "益适纯",
    "氯吡格雷": "波立维",
}

_HARD_CONDITION = {
    "高血压": "血压高",
    "高脂血症": "血脂高",
    "心房颤动": "房颤",
    "心力衰竭": "心衰",
}


def _evidence(turn: int, text: str) -> EvidenceRef:
    return EvidenceRef(quote=text, turn=turn)


def _build(scenario: dict, variant: dict, index: int) -> tuple[str, EMRExtraction]:
    age, sex = variant["age"], variant["sex"]
    condition_name, duration, detail = scenario["condition"]
    family_relation, family_condition = scenario["family"]
    hard = index == 5

    complaint_text = scenario.get("complaint_hard", scenario["complaint"]) if hard else scenario["complaint"]
    aux_sentence = scenario["aux_sentence"]
    if hard:
        aux_sentence = aux_sentence.replace("心脏彩超", "心脏超声")
        hard_condition = _HARD_CONDITION.get(condition_name, condition_name)
        denial_text = "，".join(f"{name}也没有" for name in scenario["denied"])
        allergy_text = f"{variant['allergy']}过敏" if variant["allergy"] else "没有药物过敏"
        surgery_text = "去年做过支架" if scenario["surgery"] else "手术没做过"
        history_sentence = f"{hard_condition}有{duration}，{denial_text}。{allergy_text}，{surgery_text}。"
        relation_text = (
            "老爷子" if family_relation == "父亲" else "老太太" if family_relation == "母亲" else family_relation
        )
        family_sentence = f"我{relation_text}有{family_condition}。"
    else:
        denial_text = "，".join(f"没有{name}" for name in scenario["denied"])
        if scenario["surgery"]:
            history_sentence = f"{condition_name}有{duration}，{denial_text}。没有药物过敏，去年做过支架。"
        else:
            history_sentence = f"{condition_name}有{duration}，{denial_text}。没有药物过敏，也没有做过手术。"
        if variant["allergy"]:
            history_sentence = history_sentence.replace("没有药物过敏", f"对{variant['allergy']}过敏")
        family_sentence = f"我{family_relation}有{family_condition}。"

    social_sentence = f"{variant['smoking']}；酒偶尔喝一点。{family_sentence}"
    med_names = (
        [_BRAND_NAMES.get(name, name) for name, _, _ in scenario["meds"]] if hard else [name for name, _, _ in scenario["meds"]]
    )
    meds_sentence = "我在吃" + "；".join(
        f"{name}{dose}，{_FREQ_CN[freq]}，口服"
        for name, (_, dose, freq) in zip(med_names, scenario["meds"], strict=True)
    ) + "。"

    turns = [
        ("医生", "您好，请坐。请说一下您的年龄和性别。"),
        ("患者", f"我今年{age}岁，{sex}的。"),
        ("医生", "今天主要是哪里不舒服？"),
        ("患者", complaint_text),
        ("医生", "有没有出汗、晕厥、胸痛持续不缓解这些情况？"),
        ("患者", scenario["associated"]),
        ("医生", "以前有高血压、糖尿病、冠心病这些吗？有没有药物过敏或手术史？"),
        ("患者", history_sentence),
        ("医生", "平时抽烟喝酒吗？家里人有心脏病吗？"),
        ("患者", social_sentence),
        ("医生", "最近做过什么检查？"),
        ("患者", aux_sentence),
        ("医生", "现在吃什么药？"),
        ("患者", meds_sentence),
        ("医生", f"我先给您量个血压。……血压{variant['bp']} mmHg，心率{variant['hr']}次/分。"),
        ("患者", "好的。"),
        ("医生", "我先记录一下。"),
    ]
    dialogue = "\n".join(f"{speaker}：{text}" for speaker, text in turns)

    turn = {index + 1: text for index, (_, text) in enumerate(turns)}

    conditions = [
        Condition(
            name=condition_name,
            present=True,
            duration=duration,
            detail=detail,
            evidence=[_evidence(8, turn[8])],
        )
    ]
    for denied in scenario["denied"]:
        conditions.append(
            Condition(
                name=denied,
                present=False,
                detail=f"否认{denied}",
                evidence=[_evidence(8, turn[8])],
            )
        )

    medications = [
        Medication(
            name=name,
            dose=dose,
            frequency=freq,
            route="口服",
            evidence=[_evidence(14, turn[14])],
        )
        for name, dose, freq in scenario["meds"]
    ]

    allergies = [variant["allergy"]] if variant["allergy"] else []
    past = PastHistory(
        conditions=conditions,
        medications=medications,
        surgeries=[scenario["surgery"]] if scenario["surgery"] else [],
        surgery_notes=None if scenario["surgery"] else "否认手术史",
        allergies=allergies,
        allergy_notes=f"{variant['allergy']}过敏" if variant["allergy"] else "否认药物过敏",
        evidence=[_evidence(8, turn[8])],
    )

    aux_items = [
        AuxiliaryExamItem(
            name=name,
            date="上个月",
            result=result,
            evidence=[_evidence(12, turn[12])],
        )
        for name, result in scenario["aux"]
    ]

    extraction = EMRExtraction(
        patient=PatientInfo(
            sex=sex,
            age=f"{age}岁",
            evidence=[_evidence(2, turn[2])],
        ),
        chief_complaint=ChiefComplaint(
            text=scenario["chief"],
            duration=scenario["duration"],
            evidence=[_evidence(4, turn[4])],
        ),
        present_illness=PresentIllness(
            summary=scenario["summary"],
            onset=scenario["duration"],
            symptoms=scenario["symptoms"],
            aggravating_factors=scenario["aggravating"],
            relieving_factors=scenario["relieving"],
            associated_symptoms=[],
            evidence=[_evidence(4, turn[4]), _evidence(6, turn[6])],
        ),
        past_history=past,
        personal_history=PersonalHistory(
            smoking=variant["smoking"],
            alcohol="偶尔饮酒",
            evidence=[_evidence(10, turn[10])],
        ),
        family_history=FamilyHistory(
            items=[
                FamilyHistoryItem(
                    relation=family_relation,
                    condition=family_condition,
                    evidence=[_evidence(10, turn[10])],
                )
            ],
            evidence=[_evidence(10, turn[10])],
        ),
        physical_exam=PhysicalExam(
            findings=[
                ExamFinding(
                    name="血压",
                    value=variant["bp"],
                    unit="mmHg",
                    evidence=[_evidence(15, turn[15])],
                ),
                ExamFinding(
                    name="心率",
                    value=variant["hr"],
                    unit="次/分",
                    evidence=[_evidence(15, turn[15])],
                ),
            ],
            evidence=[_evidence(15, turn[15])],
        ),
        auxiliary_exams=AuxiliaryExams(
            items=aux_items,
            evidence=[_evidence(12, turn[12])],
        ),
    )
    return dialogue, extraction


def main() -> None:
    dialogue_dir = EVAL_DIR / "dialogues"
    gold_dir = EVAL_DIR / "gold"
    dialogue_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for scenario in SCENARIOS:
        for index, variant in enumerate(VARIANTS, start=1):
            case_id = f"{scenario['key']}_{index:02d}"
            dialogue, extraction = _build(scenario, variant, index)
            (dialogue_dir / f"{case_id}.txt").write_text(dialogue, encoding="utf-8")
            (gold_dir / f"{case_id}.json").write_text(
                extraction.model_dump_json(indent=2),
                encoding="utf-8",
            )
            manifest.append(
                {
                    "id": case_id,
                    "scenario": scenario["key"],
                    "label": scenario["label"],
                    "dialogue": f"dialogues/{case_id}.txt",
                    "gold": f"gold/{case_id}.json",
                    "hard": index == 5,
                }
            )
    (EVAL_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"生成 {len(manifest)} 条评测对话：{dialogue_dir}")


if __name__ == "__main__":
    main()
