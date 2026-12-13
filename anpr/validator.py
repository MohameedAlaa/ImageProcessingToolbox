# ============================================================
# PIXELLAB ANPR: STAGE 8 — CONFIGURABLE PLATE FORMAT VALIDATOR
# SEARCH TAG: PX:ANPR:VALIDATOR
# PURPOSE: Validate normalized plate text against verified Egyptian plate rules without altering OCR.
# ============================================================
"""Stage 8 configurable Egyptian license plate format validation."""

from __future__ import annotations

from dataclasses import dataclass

from anpr.models import NormalizationResult, ValidationResult

# Official restricted 17-letter Egyptian license plate alphabet (2008/2022 standard;
# bare Alef 'ا' is included as a recognized Alef-without-hamza warning note when seen).
EGYPT_OFFICIAL_LETTERS: frozenset[str] = frozenset(
    {"أ", "ب", "ج", "د", "ر", "س", "ص", "ط", "ع", "ف", "ك", "ل", "م", "ن", "ه", "و", "ي"}
)
EGYPT_EXTENDED_ACCEPTED_LETTERS: frozenset[str] = EGYPT_OFFICIAL_LETTERS | frozenset({"ا"})


@dataclass(frozen=True)
class PlateFormatRule:
    """Configurable structural rule for an Arabic vehicle registration plate format."""

    rule_id: str
    description: str
    digit_count: int
    letter_count: int
    allowed_letters: frozenset[str] = EGYPT_OFFICIAL_LETTERS


EGYPT_STANDARD_RULES: tuple[PlateFormatRule, ...] = (
    PlateFormatRule(
        rule_id="egypt_cairo",
        description="Cairo standard plate (3 digits + 3 allowed Arabic letters)",
        digit_count=3,
        letter_count=3,
    ),
    PlateFormatRule(
        rule_id="egypt_giza",
        description="Giza standard plate (4 digits + 2 allowed Arabic letters)",
        digit_count=4,
        letter_count=2,
    ),
    PlateFormatRule(
        rule_id="egypt_governorates",
        description="Egyptian Governorates standard plate (4 digits + 3 allowed Arabic letters)",
        digit_count=4,
        letter_count=3,
    ),
)


def validate_plate_text(
    normalization: NormalizationResult,
    *,
    rules: tuple[PlateFormatRule, ...] = EGYPT_STANDARD_RULES,
    allow_bare_alef: bool = True,
) -> ValidationResult:
    """Validate normalized plate letters and digits against ``rules`` without modifying text."""
    letters = [ch for ch in normalization.arabic_letters.split() if ch]
    digits = normalization.digits_western
    l_count = len(letters)
    d_count = len(digits)

    if l_count == 0 and d_count == 0:
        return ValidationResult(
            status="invalid",
            matched_rule=None,
            governorate_hint=None,
            warnings=["No Arabic letters or digits were recognized on the plate."],
            letter_count=0,
            digit_count=0,
        )

    warnings: list[str] = []
    if l_count == 0 or d_count == 0:
        warnings.append(
            f"Incomplete plate components ({l_count} letters, {d_count} digits); "
            "Egyptian plates require both Arabic letters and digits."
        )

    # Check whether recognized letters belong to the active rule alphabet
    if rules and rules != EGYPT_STANDARD_RULES:
        base_allowed = frozenset().union(*(rule.allowed_letters for rule in rules))
        accepted_allowed = base_allowed | ({"ا"} if allow_bare_alef else set())
        set_label = "allowed plate letter set"
    else:
        accepted_allowed = EGYPT_EXTENDED_ACCEPTED_LETTERS if allow_bare_alef else EGYPT_OFFICIAL_LETTERS
        set_label = "standard Egyptian 17-letter plate set"
    disallowed = [ch for ch in letters if ch not in accepted_allowed]
    if disallowed:
        warnings.append(f"Contains letter(s) outside {set_label}: {' '.join(disallowed)}")

    if "ا" in letters and allow_bare_alef:
        warnings.append("Note: Bare Alef ('ا') detected; standard Egyptian plates typically use 'أ'.")

    for rule in rules:
        allowed_set = rule.allowed_letters | ({"ا"} if allow_bare_alef else set())
        if (
            d_count == rule.digit_count
            and l_count == rule.letter_count
            and all(ch in allowed_set for ch in letters)
        ):
            return ValidationResult(
                status="valid",
                matched_rule=rule.rule_id,
                governorate_hint=rule.description,
                warnings=warnings,
                letter_count=l_count,
                digit_count=d_count,
            )

    if not warnings:
        warnings.append(
            f"Letter/digit count ({l_count} letters, {d_count} digits) does not match standard "
            "Egyptian Cairo (3+3), Giza (4+2), or Governorates (4+3) layouts."
        )
    return ValidationResult(
        status="unknown",
        matched_rule=None,
        governorate_hint=None,
        warnings=warnings,
        letter_count=l_count,
        digit_count=d_count,
    )
