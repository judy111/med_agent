from med_agent.validation.numeric import (
    chinese_number_to_int,
    contains_numeric_value,
    frequency_canonical,
    normalize_for_match,
    normalize_medical_text,
)


def test_chinese_number_conversion():
    assert chinese_number_to_int("一百六") == 160
    assert chinese_number_to_int("一百零六") == 106
    assert chinese_number_to_int("两千三") == 2300
    assert chinese_number_to_int("十六") == 16
    assert chinese_number_to_int("二十") == 20
    assert chinese_number_to_int("abc") is None


def test_medical_text_normalization():
    normalized = normalize_medical_text("氨氯地平 5毫克，每天一次")
    assert "5mg" in normalized
    assert "qd" in normalized
    assert frequency_canonical("每晚一次") == "qn"
    assert frequency_canonical("每日两次") == "bid"


def test_compact_match_and_numeric_value():
    assert normalize_for_match("阿司匹林肠溶片 100 mg") == "阿司匹林肠溶片100mg"
    assert contains_numeric_value("血压156/94 mmHg，心率80次/分", "156/94")
    assert contains_numeric_value("血压156/94 mmHg，心率80次/分", "80")
    assert not contains_numeric_value("血压156/94 mmHg", "160/90")
