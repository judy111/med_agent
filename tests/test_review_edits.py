import pytest

from med_agent.review_edits import ReviewEditError, apply_field_updates
from med_agent.schemas.review import ReviewFieldUpdate


def test_set_scalar_field(sample_extraction):
    reviewed, changes = apply_field_updates(
        sample_extraction,
        [ReviewFieldUpdate(field="past_history.medications[0].dose", value="10mg")],
    )
    assert reviewed.past_history.medications[0].dose == "10mg"
    assert changes[0].old_value == "5mg"
    assert changes[0].new_value == "10mg"


def test_set_boolean_field(sample_extraction):
    reviewed, _ = apply_field_updates(
        sample_extraction,
        [ReviewFieldUpdate(field="past_history.conditions[1].present", value=True)],
    )
    assert reviewed.past_history.conditions[1].present is True


def test_remove_list_item(sample_extraction):
    extraction = sample_extraction.model_copy(deep=True)
    extraction.past_history.allergies = ["青霉素"]
    reviewed, changes = apply_field_updates(
        extraction,
        [ReviewFieldUpdate(field="past_history.allergies[0]", op="remove")],
    )
    assert reviewed.past_history.allergies == []
    assert changes[0].operation == "remove"
    assert changes[0].old_value == "青霉素"


def test_remove_multiple_items_keeps_remaining_order(sample_extraction):
    reviewed, _ = apply_field_updates(
        sample_extraction,
        [
            ReviewFieldUpdate(field="past_history.medications[0]", op="remove"),
            ReviewFieldUpdate(field="past_history.medications[2]", op="remove"),
        ],
    )
    assert [med.name for med in reviewed.past_history.medications] == ["阿司匹林肠溶片"]


def test_rejects_non_editable_root(sample_extraction):
    with pytest.raises(ReviewEditError):
        apply_field_updates(
            sample_extraction,
            [ReviewFieldUpdate(field="confidence.chief_complaint.text", value=0.1)],
        )


def test_rejects_invalid_value_type(sample_extraction):
    with pytest.raises(ReviewEditError):
        apply_field_updates(
            sample_extraction,
            [
                ReviewFieldUpdate(
                    field="past_history.medications[0].dose", value={"bad": "type"}
                )
            ],
        )


def test_rejects_missing_field(sample_extraction):
    with pytest.raises(ReviewEditError):
        apply_field_updates(
            sample_extraction,
            [ReviewFieldUpdate(field="past_history.medications[99].dose", value="1mg")],
        )
