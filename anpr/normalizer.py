# ============================================================
# PIXELLAB ANPR: STAGE 7 — ARABIC & DIGIT TEXT NORMALIZATION
# SEARCH TAG: PX:ANPR:NORMALIZER
# PURPOSE: Unicode NFC normalization, noise stripping, and Indic/Persian/Western digit mapping.
# ============================================================
"""Stage 7 deterministic bilingual Arabic, Latin, and numeric normalization for plates.

Design invariants:
1. Raw OCR output is always preserved separately and never overwritten.
2. Characters are NEVER silently substituted across visually similar pairs
   (Arabic ح/ج, ت/ب or Latin/digit O/0, I/1, B/8, S/5, Z/2).
3. Script identification separates ``ARABIC``, ``LATIN``, ``MIXED``, and ``UNKNOWN``.
4. Arabic-Indic/Persian digits are normalized cleanly in ``digits_western``, while
   Latin/Mixed plates preserve Western digits without Arabic-Indic conversion.
"""

from __future__ import annotations

import re
import unicodedata

from anpr.models import NormalizationResult, ScriptType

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
# Keep intra-token hyphens (e.g. NYK-8492), strip all other punctuation noise to spaces
_LATIN_NON_HYPHEN_NOISE_RE = re.compile(r"[|_.,/\\:;~`'\"\[\](){}*+=!?@#$%^&<>]+")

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


def is_latin_letter(ch: str) -> bool:
    """Return ``True`` if ``ch`` is an ASCII Latin letter (``A-Z`` or ``a-z``)."""
    if not ch or len(ch) != 1:
        return False
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def is_arabic_indic_digit(ch: str) -> bool:
    """Return ``True`` if ``ch`` is an Arabic-Indic (``٠-٩``) or Persian (``۰-۹``) digit."""
    if not ch or len(ch) != 1:
        return False
    code = ord(ch)
    return (0x0660 <= code <= 0x0669) or (0x06F0 <= code <= 0x06F9)


def identify_script(text: str) -> ScriptType:
    """Classify plate text script into ``ARABIC``, ``LATIN``, ``MIXED``, or ``UNKNOWN``.

    Uses explicit character-script evidence only; never infers script from country rules
    or returns certainty for digit-only / symbol-only ASCII strings.
    """
    if not text:
        return "UNKNOWN"
    cleaned = _NOISE_CHARS_RE.sub("", unicodedata.normalize("NFC", text))
    ar_letters = sum(1 for ch in cleaned if is_arabic_letter(ch))
    latin_letters = sum(1 for ch in cleaned if is_latin_letter(ch))
    ar_digits = sum(1 for ch in cleaned if is_arabic_indic_digit(ch))

    if ar_letters > 0 and latin_letters > 0:
        return "MIXED"
    if ar_letters > 0:
        return "ARABIC"
    if latin_letters > 0:
        return "LATIN"
    if ar_digits > 0:
        return "ARABIC"
    return "UNKNOWN"


def to_western_digits(text: str) -> str:
    """Convert Arabic-Indic and Persian digits in ``text`` to ASCII ``0-9``."""
    return text.translate(_DIGIT_TRANSLATION)


def to_arabic_indic_digits(text: str) -> str:
    """Convert ASCII ``0-9`` and Persian digits in ``text`` to Arabic-Indic ``٠-٩``."""
    western = to_western_digits(text)
    return "".join(_WESTERN_TO_ARABIC_INDIC.get(ch, ch) for ch in western)


def _clean_latin_or_mixed_segment(text: str) -> str:
    """Preserve alphanumerics and meaningful intra-token hyphens cleanly."""
    s = _LATIN_NON_HYPHEN_NOISE_RE.sub(" ", text)
    # Keep hyphen only when flanked by letter/digit on both sides
    s = re.sub(r"(?<![A-Za-z0-9\u0621-\u064A\u0660-\u0669])-|-(?![A-Za-z0-9\u0621-\u064A\u0660-\u0669])", " ", s)
    s = re.sub(r"\s*-\s*", "-", s)
    return " ".join(s.split())


def normalize_plate_text(raw_text: str) -> NormalizationResult:
    """Normalize raw OCR text using explicit script identification without cross-script loss.

    Args:
        raw_text: Logical-order text emitted by the OCR stage.

    Returns:
        ``NormalizationResult`` keeping ``raw_text`` intact alongside script-aware fields.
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
            script_type="UNKNOWN",
            latin_text="",
            recognized_text="",
        )

    # STEP 1: Canonical Unicode NFC composition and stripping of diacritics/BiDi controls.
    cleaned = unicodedata.normalize("NFC", raw_text)
    cleaned = _NOISE_CHARS_RE.sub("", cleaned)

    # STEP 2: Strip Egyptian banner header tokens ONLY when Arabic/Egyptian context exists,
    # so international English plates are never stripped erroneously and "مصر ١٢٣" stays intact.
    has_arabic_context = any(
        is_arabic_letter(ch) or is_arabic_indic_digit(ch) for ch in cleaned
    )
    english_header_removed = False
    if has_arabic_context:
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

    # STEP 3: Identify script explicitly from remaining content.
    script = identify_script(cleaned)

    if script == "ARABIC":
        cleaned_ar = _PUNCT_NOISE_RE.sub(" ", cleaned)
        cleaned_digits = to_western_digits(cleaned_ar)

        arabic_chars: list[str] = []
        western_digits: list[str] = []
        for ch in cleaned_digits:
            if is_arabic_letter(ch):
                arabic_chars.append(ch)
            elif ch.isascii() and ch.isdigit():
                western_digits.append(ch)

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
            script_type="ARABIC",
            latin_text="",
            recognized_text=display_arabic_text or normalized_text,
        )

    if script == "LATIN":
        cleaned_lat = _clean_latin_or_mixed_segment(cleaned)
        had_lowercase = any("a" <= ch <= "z" for ch in cleaned_lat)
        # Keep only uppercase ASCII letters, digits 0-9, spaces, and intra-token hyphens
        upper_lat = "".join(
            ch.upper() if is_latin_letter(ch) else ch
            for ch in cleaned_lat
            if is_latin_letter(ch) or (ch.isascii() and ch.isdigit()) or ch in (" ", "-")
        )
        canonical = _clean_latin_or_mixed_segment(upper_lat)
        digits_w = "".join(ch for ch in canonical if ch.isdigit())
        if had_lowercase:
            notes.append("Normalized lowercase Latin letters to uppercase plate convention.")
        return NormalizationResult(
            raw_text=raw_text,
            normalized_text=canonical,
            display_arabic_text="",
            arabic_letters="",
            digits_western=digits_w,
            digits_arabic_indic="",
            header_tokens_removed=removed_headers,
            notes=notes,
            script_type="LATIN",
            latin_text=canonical,
            recognized_text=canonical,
        )

    if script == "MIXED":
        # Preserve original logical sequence of Arabic + Latin + digit tokens
        cleaned_mix = _clean_latin_or_mixed_segment(cleaned)
        had_lowercase = any("a" <= ch <= "z" for ch in cleaned_mix)
        seq_raw_chars: list[str] = []
        for ch in cleaned_mix:
            if is_latin_letter(ch):
                seq_raw_chars.append(ch.upper())
            elif is_arabic_letter(ch) or ch.isdigit() or ch in (" ", "-"):
                seq_raw_chars.append(ch)
        recognized_mix = _clean_latin_or_mixed_segment("".join(seq_raw_chars))
        normalized_mix = _clean_latin_or_mixed_segment(to_western_digits(recognized_mix))

        ar_only = " ".join(ch for ch in normalized_mix if is_arabic_letter(ch))
        lat_tokens = " ".join(
            tok for tok in normalized_mix.split() if any(is_latin_letter(c) for c in tok)
        )
        digits_w = "".join(ch for ch in normalized_mix if ch.isascii() and ch.isdigit())
        if had_lowercase:
            notes.append("Normalized lowercase Latin letters to uppercase while preserving mixed order.")
        notes.append("Preserved mixed Arabic/Latin logical token sequence without cross-script substitution.")

        return NormalizationResult(
            raw_text=raw_text,
            normalized_text=normalized_mix,
            display_arabic_text="",
            arabic_letters=ar_only,
            digits_western=digits_w,
            digits_arabic_indic="",
            header_tokens_removed=removed_headers,
            notes=notes,
            script_type="MIXED",
            latin_text=lat_tokens,
            recognized_text=recognized_mix,
        )

    # UNKNOWN script (e.g. Western digits only without script evidence, or symbols only)
    digits_w = "".join(ch for ch in cleaned if ch.isascii() and ch.isdigit())
    if digits_w:
        notes.append("Digits recognized without Arabic or Latin script context; preserved verbatim.")
    return NormalizationResult(
        raw_text=raw_text,
        normalized_text=digits_w,
        display_arabic_text="",
        arabic_letters="",
        digits_western=digits_w,
        digits_arabic_indic="",
        header_tokens_removed=removed_headers,
        notes=notes,
        script_type="UNKNOWN",
        latin_text="",
        recognized_text=digits_w,
    )
