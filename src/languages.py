"""
Universal language registry and lightweight script detection for ScreenHelper.
Single source of truth for language names (English & Chinese for HY-MT),
script detection (TranslateGemma / HY-MT), and already-in-target checks.
"""
from typing import Dict, List, Tuple

# Ordered by common usage: (code, English name, Chinese name for HY-MT)
LANGUAGE_LIST: List[Tuple[str, str, str]] = [
    ("en", "English", "英语"),
    ("vi", "Vietnamese", "越南语"),
    ("zh", "Chinese", "中文"),
    ("ja", "Japanese", "日语"),
    ("ko", "Korean", "韩语"),
    ("es", "Spanish", "西班牙语"),
    ("fr", "French", "法语"),
    ("de", "German", "德语"),
    ("pt", "Portuguese", "葡萄牙语"),
    ("ru", "Russian", "俄语"),
    ("th", "Thai", "泰语"),
    ("id", "Indonesian", "印度尼西亚语"),
    ("it", "Italian", "意大利语"),
    ("ar", "Arabic", "阿拉伯语"),
    ("hi", "Hindi", "印地语"),
    ("tr", "Turkish", "土耳其语"),
    ("pl", "Polish", "波兰语"),
    ("nl", "Dutch", "荷兰语"),
]

LANG_NAMES: Dict[str, str] = {code: en for code, en, _ in LANGUAGE_LIST}
LANG_NAMES_ZH: Dict[str, str] = {code: zh for code, _, zh in LANGUAGE_LIST}

_VI_CHARS = frozenset(
    "ăâđêôơưĂÂĐÊÔƠƯ"
    "áàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠẤẦẨẪẬẮẰẲẴẶÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ"
)


def normalize_lang_code(code: str) -> str:
    clean = (code or "en").strip().lower()
    return clean if clean else "en"


def get_language_name(code: str) -> str:
    c = normalize_lang_code(code)
    return LANG_NAMES.get(c, c.upper())


def get_language_name_zh(code: str) -> str:
    c = normalize_lang_code(code)
    return LANG_NAMES_ZH.get(c, get_language_name(c))


def detect_source_lang(text: str, target: str = "en") -> Tuple[str, str]:
    """
    Lightweight Unicode script detector returning (English Name, ISO code).
    Supports CJK (Japanese/Korean/Chinese), Thai, Russian/Cyrillic, Arabic,
    Hindi/Devanagari, Vietnamese, and defaults to English (or Vietnamese when target is en).
    """
    if any(0x3040 <= ord(c) <= 0x30FF for c in text):
        return "Japanese", "ja"
    if any(0xAC00 <= ord(c) <= 0xD7AF for c in text):
        return "Korean", "ko"
    if any(0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF for c in text):
        return "Chinese", "zh"
    if any(0x0E00 <= ord(c) <= 0x0E7F for c in text):
        return "Thai", "th"
    if any(0x0400 <= ord(c) <= 0x04FF for c in text):
        return "Russian", "ru"
    if any(0x0600 <= ord(c) <= 0x06FF for c in text):
        return "Arabic", "ar"
    if any(0x0900 <= ord(c) <= 0x097F for c in text):
        return "Hindi", "hi"

    letters = sum(1 for c in text if c.isalpha())
    if letters >= 3:
        vi_count = sum(1 for c in text if c in _VI_CHARS)
        if vi_count / letters >= 0.08:
            return "Vietnamese", "vi"

    tgt = normalize_lang_code(target)
    return ("Vietnamese", "vi") if tgt == "en" else ("English", "en")


def is_already_target(text: str, target: str) -> bool:
    """Skips redundant translation when text is unmistakably already in the target script."""
    tgt = normalize_lang_code(target)
    letters = sum(1 for c in text if c.isalpha())
    if letters < 4:
        return False

    if tgt == "vi":
        return letters >= 6 and (sum(1 for c in text if c in _VI_CHARS) / letters >= 0.12)
    if tgt == "ja":
        return any(0x3040 <= ord(c) <= 0x30FF for c in text)
    if tgt == "ko":
        return sum(1 for c in text if 0xAC00 <= ord(c) <= 0xD7AF) / letters >= 0.35
    if tgt == "zh":
        has_kana = any(0x3040 <= ord(c) <= 0x30FF for c in text)
        if has_kana:
            return False
        han = sum(1 for c in text if 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF)
        return han / letters >= 0.50
    if tgt == "th":
        return sum(1 for c in text if 0x0E00 <= ord(c) <= 0x0E7F) / letters >= 0.40
    if tgt == "ru":
        return sum(1 for c in text if 0x0400 <= ord(c) <= 0x04FF) / letters >= 0.50
    if tgt == "ar":
        return sum(1 for c in text if 0x0600 <= ord(c) <= 0x06FF) / letters >= 0.50
    if tgt == "hi":
        return sum(1 for c in text if 0x0900 <= ord(c) <= 0x097F) / letters >= 0.50
    return False
