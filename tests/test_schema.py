from med_agent.schemas.emr import EMRExtraction


def test_schema_tolerates_null_lists_and_objects():
    extraction = EMRExtraction.model_validate(
        {
            "patient": None,
            "chief_complaint": {"text": "胸闷", "duration": None, "evidence": None},
            "present_illness": {"symptoms": None, "evidence": None},
            "past_history": {"conditions": None, "medications": None},
            "physical_exam": {"findings": None},
        }
    )
    assert extraction.patient.sex is None
    assert extraction.chief_complaint.evidence == []
    assert extraction.present_illness.symptoms == []
    assert extraction.past_history.conditions == []
    assert extraction.past_history.medications == []
    assert extraction.physical_exam.findings == []


def test_condition_present_defaults_true_when_null():
    extraction = EMRExtraction.model_validate(
        {"past_history": {"conditions": [{"name": "高血压", "present": None}]}}
    )
    assert extraction.past_history.conditions[0].present is True
