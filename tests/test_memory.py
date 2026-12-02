from med_agent.graph.emr_graph import run_emr_graph
from med_agent.memory import MemoryStore
from med_agent.schemas.dialogue import parse_dialogue
from med_agent.schemas.emr import Medication
from med_agent.schemas.memory import PatientMemory
from med_agent.templates import render_emr
from med_agent.validation.engine import get_rule_validator


def test_memory_store_scope_isolation_and_merge(tmp_path, sample_extraction):
    store = MemoryStore(tmp_path)
    result = store.write("patient-a", sample_extraction, "case-1")
    assert result.written is True
    memory = store.recall("patient-a")
    assert "高血压" in memory.diagnoses
    assert "糖尿病" not in memory.diagnoses
    assert "阿司匹林肠溶片" in memory.medications
    assert store.recall("patient-b").is_empty

    repeat = store.write("patient-a", sample_extraction, "case-1")
    assert repeat.written is False


def test_memory_store_handles_corrupt_file(tmp_path):
    store = MemoryStore(tmp_path)
    path = store._path("patient-a")
    path.write_text("{not-json", encoding="utf-8")
    assert store.recall("patient-a").is_empty


def test_memory_allergy_conflict_and_omission(sample_dialogue_text, sample_extraction):
    dialogue = parse_dialogue(sample_dialogue_text)
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.medications.append(Medication(name="阿莫西林", evidence=[]))
    memory = PatientMemory(scope_id="patient-a", allergies=["青霉素"])
    record = render_emr(extraction)
    report = get_rule_validator().validate(dialogue, extraction, record, memory=memory)
    assert any(issue.type == "memory_allergy_conflict" for issue in report.issues)
    assert any(issue.type == "memory_allergy_omitted" for issue in report.issues)
    assert report.recommended_action == "human_review"


def test_memory_clinical_context_is_compact():
    memory = PatientMemory(
        scope_id="patient-a",
        allergies=["青霉素"],
        diagnoses=["高血压"],
        medications=["阿司匹林肠溶片"],
    )
    context = memory.to_clinical_context()
    assert "诊断：高血压" in context
    assert "过敏：青霉素" in context
    assert "用药：阿司匹林肠溶片" in context
    assert "注意：" not in context
    assert PatientMemory(scope_id="patient-a").to_clinical_context() == ""


def test_memory_prompt_compresses_diagnoses_but_keeps_allergies():
    memory = PatientMemory(
        scope_id="patient-a",
        allergies=[f"过敏原{item}" for item in range(30)],
        diagnoses=[f"诊断{item}" for item in range(30)],
        medications=[f"药物{item}" for item in range(25)],
    )
    prompt = memory.to_prompt(max_items=5)
    assert "诊断29" in prompt
    assert "诊断24" not in prompt
    assert "另有 25 项从略" in prompt
    # 过敏史是硬约束，不随 prompt 压缩丢掉。
    assert "过敏原0" in prompt
    assert "过敏原29" in prompt


def test_memory_diagnosis_omission_is_info(sample_dialogue_text, sample_extraction):
    dialogue = parse_dialogue(sample_dialogue_text)
    memory = PatientMemory(scope_id="patient-a", diagnoses=["冠心病"])
    record = render_emr(sample_extraction)
    report = get_rule_validator().validate(
        dialogue, sample_extraction, record, memory=memory
    )
    omitted = [issue for issue in report.issues if issue.type == "memory_diagnosis_omitted"]
    assert omitted and omitted[0].severity == "info"
    assert report.recommended_action == "pass"


def test_graph_writes_and_recalls_patient_scope(
    monkeypatch, tmp_path, sample_dialogue_text
):
    store = MemoryStore(tmp_path)
    monkeypatch.setattr("med_agent.graph.emr_graph.get_memory_store", lambda: store)
    result = run_emr_graph(sample_dialogue_text, patient_id="patient-a", case_id="case-1")
    assert result["finalized"] is True
    assert result["memory_write"]["written"] is True
    memory = store.recall("patient-a")
    assert "高血压" in memory.diagnoses
    assert "阿司匹林肠溶片" in memory.medications

    second = run_emr_graph(sample_dialogue_text, patient_id="patient-a", case_id="case-2")
    recall_trace = next(item for item in second["trace"] if item["node"] == "emr.memory_recall")
    assert recall_trace["status"] == "hit"
