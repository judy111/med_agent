"""病历抽取结果的结构化 Schema。

设计原则：
1. 每个临床事实都携带原文证据（quote + 轮次），便于校验和医生追溯；
2. 只抽取对话中明确出现的信息，缺失就留空，不生成初步诊断 / 处理意见；
3. 字段尽量扁平，方便 Function Calling 和模板渲染。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    """容忍模型返回 null 的宽松基类。

    Function Calling 有时会把数组字段返回成 null，或把嵌套对象返回成 null。
    这里在进入 Pydantic 严格校验前把它们还原成默认值，避免整份抽取失败；
    真正缺失的信息仍由校验 Agent 报告。
    """

    model_config = ConfigDict(extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def _coerce_none_values(cls, data):
        if not isinstance(data, dict):
            return data
        for name, field in cls.model_fields.items():
            if name not in data:
                continue
            value = data[name]
            if value is None:
                if field.default_factory is not None:
                    data[name] = field.default_factory()
                elif field.annotation is str:
                    data[name] = ""
                continue
            # 模型偶尔把数组字段返回成单个对象/字符串，包装成列表避免整单失败。
            if field.default_factory is list and not isinstance(value, list):
                data[name] = [value]
        return data


class EvidenceRef(StrictModel):
    """原文证据。quote 必须逐字摘自对话。"""

    model_config = ConfigDict(extra="ignore")

    quote: str = Field(description="逐字摘自对话原文的引用，不要改写")
    turn: int | None = Field(default=None, description="该引用所在的对话轮次编号，可选")


class PatientInfo(StrictModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = Field(default=None, description="患者姓名；对话未出现则留空")
    sex: Literal["男", "女", "未知"] | None = Field(default=None, description="性别；未提及留空")
    age: str | None = Field(default=None, description="年龄，如“58岁”；未提及留空")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="患者基本信息的原文依据")


class ChiefComplaint(StrictModel):
    model_config = ConfigDict(extra="ignore")

    text: str | None = Field(default=None, description="主诉，如“反复胸闷、心悸1个月，活动后加重”")
    duration: str | None = Field(default=None, description="主诉持续时间，如“1个月”")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="主诉的原文依据")


class PresentIllness(StrictModel):
    model_config = ConfigDict(extra="ignore")

    summary: str | None = Field(default=None, description="现病史摘要，必须只依据原文，不得推断")
    onset: str | None = Field(default=None, description="起病时间/诱因")
    symptoms: list[str] = Field(default_factory=list, description="主要症状")
    aggravating_factors: list[str] = Field(default_factory=list, description="加重或诱发因素")
    relieving_factors: list[str] = Field(default_factory=list, description="缓解因素")
    associated_symptoms: list[str] = Field(default_factory=list, description="伴随症状")
    treatment_history: str | None = Field(default=None, description="本次起病后的诊治经过")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="现病史的原文依据")


class Condition(StrictModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="疾病名称，如高血压、糖尿病、冠心病")
    present: bool = Field(default=True, description="对话是否明确该疾病存在；明确否认时填 false")
    duration: str | None = Field(default=None, description="病程")
    detail: str | None = Field(default=None, description="控制情况、治疗情况等原文信息")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="该疾病史的原文依据")

    @field_validator("present", mode="before")
    @classmethod
    def _default_present(cls, value):
        return True if value is None else value


class Medication(StrictModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="药物名称，优先使用对话中出现的通用名或商品名")
    dose: str | None = Field(default=None, description="单次剂量，如“5mg”；未提及留空")
    frequency: str | None = Field(default=None, description="频次，如“qd”“bid”“每晚一次”")
    route: str | None = Field(default=None, description="给药途径，如“口服”")
    duration: str | None = Field(default=None, description="用药时长；未提及留空")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="该用药信息的原文依据")


class PastHistory(StrictModel):
    model_config = ConfigDict(extra="ignore")

    conditions: list[Condition] = Field(default_factory=list, description="既往疾病史")
    medications: list[Medication] = Field(default_factory=list, description="长期或近期用药")
    surgeries: list[str] = Field(default_factory=list, description="手术史；没有明确手术史时留空")
    surgery_notes: str | None = Field(default=None, description="如“否认手术史”等明确表述")
    allergies: list[str] = Field(default_factory=list, description="明确的过敏原；没有明确过敏原时留空")
    allergy_notes: str | None = Field(default=None, description="如“否认药物过敏”等明确表述")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="既往史的原文依据")


class PersonalHistory(StrictModel):
    model_config = ConfigDict(extra="ignore")

    smoking: str | None = Field(default=None, description="吸烟史，包括年限和量")
    alcohol: str | None = Field(default=None, description="饮酒史")
    other: str | None = Field(default=None, description="职业、居住等其他个人史")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="个人史的原文依据")


class FamilyHistoryItem(StrictModel):
    model_config = ConfigDict(extra="ignore")

    relation: str = Field(description="亲属关系，如父亲、母亲、兄弟")
    condition: str = Field(description="疾病或事件，如冠心病、支架植入")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="家族史的原文依据")


class FamilyHistory(StrictModel):
    model_config = ConfigDict(extra="ignore")

    items: list[FamilyHistoryItem] = Field(default_factory=list, description="家族史条目")
    notes: str | None = Field(default=None, description="如“否认家族遗传病史”等明确表述")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="家族史的原文依据")


class ExamFinding(StrictModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="查体项目，如血压、心率、心肺听诊")
    value: str = Field(description="查体结果，如“156/94”“80”“未闻及明显异常”")
    unit: str | None = Field(default=None, description="单位，如 mmHg、次/分")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="查体结果的原文依据")


class PhysicalExam(StrictModel):
    model_config = ConfigDict(extra="ignore")

    findings: list[ExamFinding] = Field(default_factory=list, description="体格检查结果")
    notes: str | None = Field(default=None, description="其他查体说明")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="体格检查的原文依据")


class AuxiliaryExamItem(StrictModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="检查名称，如心电图、心脏彩超、社区血压")
    date: str | None = Field(default=None, description="检查时间，如“上个月”")
    result: str = Field(description="检查结果，必须来自原文")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="检查结果的原文依据")


class AuxiliaryExams(StrictModel):
    model_config = ConfigDict(extra="ignore")

    items: list[AuxiliaryExamItem] = Field(default_factory=list, description="辅助检查结果")
    notes: str | None = Field(default=None, description="其他辅助检查说明")
    evidence: list[EvidenceRef] = Field(default_factory=list, description="辅助检查的原文依据")


class EMRExtraction(StrictModel):
    """Function Calling 的完整输出 Schema。"""

    model_config = ConfigDict(extra="ignore")

    patient: PatientInfo = Field(default_factory=PatientInfo)
    chief_complaint: ChiefComplaint = Field(default_factory=ChiefComplaint)
    present_illness: PresentIllness = Field(default_factory=PresentIllness)
    past_history: PastHistory = Field(default_factory=PastHistory)
    personal_history: PersonalHistory = Field(default_factory=PersonalHistory)
    family_history: FamilyHistory = Field(default_factory=FamilyHistory)
    physical_exam: PhysicalExam = Field(default_factory=PhysicalExam)
    auxiliary_exams: AuxiliaryExams = Field(default_factory=AuxiliaryExams)
    confidence: dict[str, float] = Field(
        default_factory=dict,
        description="字段路径 -> 0~1 置信度，如 chief_complaint.text、past_history.medications[0].dose",
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def _sanitize_confidence(cls, value):
        if not isinstance(value, dict):
            return {}
        cleaned: dict[str, float] = {}
        for key, item in value.items():
            try:
                number = float(item)
            except (TypeError, ValueError):
                continue
            cleaned[str(key)] = max(0.0, min(1.0, number))
        return cleaned
