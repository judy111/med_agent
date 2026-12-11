"""中文数字、剂量单位和频次的归一化。"""

from __future__ import annotations

import re
import unicodedata

CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}

UNIT_CANON = {
    "毫克": "mg",
    "微克": "ug",
    "克": "g",
    "毫升": "ml",
    "毫米汞柱": "mmhg",
    "次/分": "bpm",
    "次每分钟": "bpm",
    "次/分钟": "bpm",
    "片": "片",
    "粒": "粒",
    "年": "年",
    "个月": "个月",
    "月": "月",
    "周": "周",
    "天": "天",
    "日": "日",
    "小时": "小时",
    "分钟": "分钟",
    "次": "次",
    "岁": "岁",
    "单位": "u",
}

_UNIT_ALTERNATION = "|".join(
    sorted((re.escape(unit) for unit in UNIT_CANON), key=len, reverse=True)
)

_FREQUENCY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:每日|每天|一日|1日|1天)\s*(?:一次|1次)"), "qd"),
    (re.compile(r"(?:每日|每天|一日|1日|1天)\s*(?:两次|2次|二次)"), "bid"),
    (re.compile(r"(?:每日|每天|一日|1日|1天)\s*(?:三次|3次|三次)"), "tid"),
    (re.compile(r"(?:每日|每天|一日|1日|1天)\s*(?:四次|4次)"), "qid"),
    (re.compile(r"每(?:晚|夜)(?:一次|1次)?"), "qn"),
    (re.compile(r"睡前(?:一次|1次)?"), "qn"),
    (re.compile(r"隔日(?:一次|1次)?"), "qod"),
    (re.compile(r"必要时"), "prn"),
    (re.compile(r"\bqd\b"), "qd"),
    (re.compile(r"\bbid\b"), "bid"),
    (re.compile(r"\btid\b"), "tid"),
    (re.compile(r"\bqid\b"), "qid"),
    (re.compile(r"\bqn\b"), "qn"),
    (re.compile(r"\bqod\b"), "qod"),
    (re.compile(r"\bprn\b"), "prn"),
]

_FREQUENCY_VARIANTS = {
    "qd": {"qd", "每日一次", "每天一次", "一日一次", "1次/日", "1日1次", "每天1次"},
    "bid": {"bid", "每日两次", "每天两次", "一日两次", "2次/日", "1日2次", "每天2次"},
    "tid": {"tid", "每日三次", "每天三次", "一日三次", "3次/日", "1日3次", "每天3次"},
    "qid": {"qid", "每日四次", "每天四次", "一日四次", "4次/日", "1日4次", "每天4次"},
    "qn": {"qn", "每晚一次", "每晚", "睡前", "睡前一次"},
    "qod": {"qod", "隔日一次", "隔日"},
    "prn": {"prn", "必要时"},
}

_ROUTE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"口服|\bpo\b"), "po"),
    (re.compile(r"静脉|静滴|静推|\biv\b"), "iv"),
    (re.compile(r"肌肉注射|肌注|\bim\b"), "im"),
    (re.compile(r"皮下|\bsc\b"), "sc"),
    (re.compile(r"舌下|\bsl\b"), "sl"),
    (re.compile(r"吸入"), "inh"),
]

_ROUTE_VARIANTS = {
    "po": {"po", "口服", "吃", "服用"},
    "iv": {"iv", "静脉", "静滴", "静推"},
    "im": {"im", "肌注", "肌肉注射"},
    "sc": {"sc", "皮下"},
    "sl": {"sl", "舌下"},
    "inh": {"inh", "吸入"},
}

_BP_RE = re.compile(r"\d{2,3}\s*/\s*\d{2,3}")
_NUMBER_UNIT_RE = re.compile(
    rf"(\d+(?:\.\d+)?)\s*({_UNIT_ALTERNATION})",
    re.IGNORECASE,
)
_CN_NUMBER_UNIT_RE = re.compile(
    rf"([零〇一二两三四五六七八九十百千]+)\s*({_UNIT_ALTERNATION})"
)
_MASS_TO_MG = {"g": 1000.0, "mg": 1.0, "ug": 0.001}
_DOSE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|ug|g)", re.IGNORECASE)


def to_halfwidth(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def chinese_number_to_int(value: str) -> int | None:
    """把常见中文数字转成整数，支持“一百六”这类口语表达。

    无法识别或包含非数字字符时返回 None。
    """
    value = (value or "").strip()
    if not value:
        return None
    if value.isdigit():
        return int(value)
    if any(char not in CN_DIGITS and char not in CN_UNITS for char in value):
        return None

    total = 0
    current = 0
    seen = False
    for char in value:
        if char in CN_DIGITS:
            current = CN_DIGITS[char]
            seen = True
        else:
            unit = CN_UNITS[char]
            if current == 0:
                current = 1
            total += current * unit
            current = 0
            seen = True
    if not seen:
        return None
    if current:
        total += current

    # 口语“一百六”=160、“两千三”=2300；带“零”时按标准读法处理。
    # 标准解析已把末尾数字当个位，这里补成十位/百位。
    if "零" not in value and "〇" not in value and value[-1] in CN_DIGITS:
        last_digit = CN_DIGITS[value[-1]]
        if last_digit and not value.endswith("十") and len(value) >= 2:
            if "百" in value and "十" not in value:
                total += last_digit * 9
            elif "千" in value and "十" not in value:
                total += last_digit * 99
    return total


def _replace_cn_unit(match: re.Match[str]) -> str:
    number = chinese_number_to_int(match.group(1))
    if number is None:
        return match.group(0)
    return f"{number}{UNIT_CANON.get(match.group(2), match.group(2))}"


def _replace_arabic_unit(match: re.Match[str]) -> str:
    return f"{match.group(1)}{UNIT_CANON.get(match.group(2), match.group(2))}"


def normalize_medical_text(text: str) -> str:
    """统一全角/半角、中文数字、单位、频次和给药途径，便于规则匹配。"""
    text = to_halfwidth(text or "")
    text = _CN_NUMBER_UNIT_RE.sub(_replace_cn_unit, text)
    text = _NUMBER_UNIT_RE.sub(_replace_arabic_unit, text)
    # 统一 “5 mg” / “5mg”
    text = re.sub(r"(\d)\s+(mg|ug|g|ml|mmhg|bpm|片|粒|u)\b", r"\1\2", text, flags=re.IGNORECASE)
    for pattern, canonical in _FREQUENCY_PATTERNS:
        text = pattern.sub(canonical, text)
    for pattern, canonical in _ROUTE_PATTERNS:
        text = pattern.sub(canonical, text)
    return text.lower()


def normalize_for_match(text: str) -> str:
    """用于“是否出现”的紧凑匹配文本，保留数字、字母、汉字、小数点和斜杠。"""
    text = normalize_medical_text(text)
    return re.sub(r"[^0-9a-z一-鿿/.]", "", text)


def normalize_dose(dose: str | None) -> str:
    return normalize_for_match(dose or "")


def extract_dose_values_mg(text: str | None) -> set[float]:
    """抽取文本中的质量剂量并统一换算为 mg，用于跨单位比较。"""
    normalized = normalize_medical_text(text or "")
    values: set[float] = set()
    for match in _DOSE_RE.finditer(normalized):
        unit = match.group(2).lower()
        values.add(round(float(match.group(1)) * _MASS_TO_MG[unit], 6))
    return values


def dose_matches_text(dose: str | None, text: str) -> bool:
    """判断 dose（如 0.005g）是否以等价剂量出现在 text（如 5mg）中。"""
    dose_values = extract_dose_values_mg(dose)
    if not dose_values:
        return False
    return bool(dose_values & extract_dose_values_mg(text))


def frequency_canonical(frequency: str | None) -> str:
    if not frequency:
        return ""
    text = normalize_medical_text(frequency)
    for canonical, variants in _FREQUENCY_VARIANTS.items():
        if canonical in text:
            return canonical
        for variant in variants:
            if normalize_for_match(variant) in normalize_for_match(text):
                return canonical
    compact = normalize_for_match(text)
    if compact in {"qn", "qd", "bid", "tid", "qid", "qod", "prn"}:
        return compact
    return compact


def frequency_variants(canonical: str) -> set[str]:
    if not canonical:
        return set()
    values = _FREQUENCY_VARIANTS.get(canonical, {canonical})
    return {v.lower() for v in values}


def route_canonical(route: str | None) -> str:
    if not route:
        return ""
    text = normalize_medical_text(route)
    for canonical, variants in _ROUTE_VARIANTS.items():
        if canonical in text:
            return canonical
        for variant in variants:
            if normalize_for_match(variant) in normalize_for_match(text):
                return canonical
    return normalize_for_match(text)


def route_variants(canonical: str) -> set[str]:
    if not canonical:
        return set()
    return _ROUTE_VARIANTS.get(canonical, {canonical})


def has_digits(text: str | None) -> bool:
    return bool(re.search(r"\d", to_halfwidth(text or "")))


def extract_numeric_tokens(text: str) -> set[str]:
    normalized = normalize_medical_text(text)
    tokens: set[str] = set()
    for match in _BP_RE.finditer(normalized):
        tokens.add(re.sub(r"\s+", "", match.group(0)))
    for match in _NUMBER_UNIT_RE.finditer(normalized):
        tokens.add(f"{match.group(1)}{UNIT_CANON.get(match.group(2), match.group(2))}")
    return tokens


def contains_numeric_value(text: str, value: str) -> bool:
    """判断 value（如 156/94、5mg）是否在原对话中出现。"""
    if not value:
        return True
    normalized_value = normalize_for_match(value)
    normalized_text = normalize_for_match(text)
    if not normalized_value:
        return True
    if normalized_value in normalized_text:
        return True
    # 有时 value 只给数字，单位放在单独的 unit 字段，允许数字单独命中。
    if normalized_value.isdigit() and normalized_value in normalized_text:
        return True
    # 中文数字版本再比较一次。
    value_with_numbers = normalize_for_match(normalize_medical_text(value))
    return bool(value_with_numbers and value_with_numbers in normalized_text)
