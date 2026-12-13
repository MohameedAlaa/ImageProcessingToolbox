# ============================================================
# PIXELLAB ANPR: STAGE 7 — ARABIC & DIGIT TEXT NORMALIZATION
# SEARCH TAG: PX:ANPR:NORMALIZER
# PURPOSE: Unicode NFC normalization, noise stripping, and Indic/Persian/Western digit mapping.
# ============================================================
"""Stage 7 deterministic Arabic and numeric normalization for license plates.

Design invariants:
1. Raw OCR output is always preserved separately and never overwritten.
2. Arabic letters are NEVER silently substituted with visually similar letters.
3. Digits across Arabic-Indic (U+0660..U+0669), Persian (U+06F0..U+06F9), and
   Western ASCII (0..9) are normalized cleanly into consistent internal fields.
"""

from __future__ import annotations

import re
import unicodedata

from anpr.models import NormalizationResult

# Arabic-Indic digits (٠-٩) and Persian/Extended Arabic-Indic digits (۰-۹) -> Western ASCII
_ARABIC_INDIC_TO_WESTERN = {chr(0x0660 + i): str(i) for i in range(10)}
_PERSIAN_TO_WESTERN = {chr(0x06F0 + i): str(i) for i in range(10)}
_WESTERN_TO_ARABIC_INDIC = {str(i): chr(0x0660 + i) for i in range(10)}
_DIGIT_TRANSLATION = str.maketrans({**_ARABIC_INDIC_TO_WESTERN, **_PERSIAN_TO_WESTERN})

# Diacritics (tashkeel), tatweel, and invisible BiDi / zero-width formatting controls
_NOISE_CHARS_RE = re.compile(
    r"[\u064B-\u065F\u0670\u0640\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]"
)
_PUNCT_NOISE_RE = re.compile(r"[|_\-.,/\\:;~`'\"\[\](){}*+=!?@#$%^&<>]+")

# Header tokens that may appear on Egyptian plate top banners
_HEADER_WORDS = ("مصر", "EGYPT", "Egypt", "egypt")


def is_arabic_letter(ch: str) -> bool:
    """Return ``True`` if ``ch`` is an Arabic-script letter (excluding digits/punctuation)."""
    if not ch or len(ch) != 1:
        return False
    code = ord(ch)
    # Exclude Arabic-Indic digits (0660-0669) and Extended Arabic-Indic digits (06F0-06F9)
    if (0x0660 <= code <= 0x0669) or (0x06F0 <= code <= 0x06F9):
        return False
    return (0x0621 <= code <= 0x064A) or (0x0671 <= code <= 0x06D3)


def to_western_digits(text: str) -> str:
    """Convert Arabic-Indic and Persian digits in ``text`` to ASCII ``0-9``."""
    return text.translate(_DIGIT_TRANSLATION)


def to_arabic_indic_digits(text: str) -> str:
    """Convert ASCII ``0-9`` and Persian digits in ``text`` to Arabic-Indic ``٠-٩``."""
    western = to_western_digits(text)
    return "".join(_WESTERN_TO_ARABIC_INDIC.get(ch, ch) for ch in western)


def normalize_plate_text(raw_text: str) -> NormalizationResult:
    """Normalize raw OCR text into clean Arabic letters and unified digit representations.

    Args:
        raw_text: Logical-order text emitted by the OCR stage.

    Returns:
        ``NormalizationResult`` keeping ``raw_text`` intact alongside canonical fields.
    """
    notes: list[str] = []
    removed_headers: list[str] = []

    if not raw_text:
        return NormalizationResult(
            raw_text="",
            normalized_text="",
            display_arabic_text="",
            arabic_letters="",
            digits_western="",
            digits_arabic_indic="",
            header_tokens_removed=[],
            notes=["Empty OCR text."],
        )

    # STEP 1: Canonical Unicode NFC composition and stripping of diacritics/BiDi controls.
    cleaned = unicodedata.normalize("NFC", raw_text)
    cleaned = _NOISE_CHARS_RE.sub("", cleaned)

    # STEP 2: Remove known standalone plate header banners ("مصر", "EGYPT") safely.
    # Strip English "EGYPT" tokens unconditionally; strip "مصر" only when an English
    # header was also present or other Arabic letters remain (so a real plate with
    # letters "م ص ر" alone is never silently wiped out).
    english_header_removed = False
    for hdr in ("EGYPT", "Egypt", "egypt"):
        if re.search(rf"(?<![A-Za-z]){re.escape(hdr)}(?![A-Za-z])", cleaned):
            cleaned = re.sub(rf"(?<![A-Za-z]){re.escape(hdr)}(?![A-Za-z])", " ", cleaned)
            removed_headers.append(hdr)
            english_header_removed = True

    if "مصر" in cleaned:
        candidate = cleaned.replace("مصر", " ")
        remaining_arabic = any(is_arabic_letter(ch) for ch in candidate)
        if english_header_removed or remaining_arabic:
            cleaned = candidate
            removed_headers.append("مصر")

    if removed_headers:
        notes.append(f"Removed plate header tokens: {', '.join(removed_headers)}")

    # STEP 3: Strip punctuation noise and normalize all digit scripts to Western ASCII.
    cleaned = _PUNCT_NOISE_RE.sub(" ", cleaned)
    cleaned_digits = to_western_digits(cleaned)

    # STEP 4: Extract preserved Arabic letters (unchanged!) and Western digits separately.
    arabic_chars: list[str] = []
    western_digits: list[str] = []
    other_alnum: list[str] = []

    for ch in cleaned_digits:
        if is_arabic_letter(ch):
            arabic_chars.append(ch)
        elif ch.isascii() and ch.isdigit():
            western_digits.append(ch)
        elif ch.isalpha() and ch.isascii():
            other_alnum.append(ch)

    if other_alnum:
        notes.append(
            f"Ignored non-Arabic Latin characters outside header: {''.join(other_alnum)}"
        )

    letters_spaced = " ".join(arabic_chars)
    digits_w = "".join(western_digits)
    digits_ar = to_arabic_indic_digits(digits_w)

    if letters_spaced and digits_w:
        normalized_text = f"{letters_spaced} {digits_w}"
        display_arabic_text = f"{letters_spaced} {digits_ar}"
    elif letters_spaced:
        normalized_text = letters_spaced
        display_arabic_text = letters_spaced
    elif digits_w:
        normalized_text = digits_w
        display_arabic_text = digits_ar
    else:
        normalized_text = ""
        display_arabic_text = ""

    return NormalizationResult(
        raw_text=raw_text,
        normalized_text=normalized_text,
        display_arabic_text=display_arabic_text,
        arabic_letters=letters_spaced,
        digits_western=digits_w,
        digits_arabic_indic=digits_ar,
        header_tokens_removed=removed_headers,
        notes=notes,
    )
