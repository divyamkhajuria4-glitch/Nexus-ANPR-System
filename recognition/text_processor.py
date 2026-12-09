"""OCR text normalization and Indian registration pattern checks.

By default, normalization only upper-cases text and strips whitespace/punctuation
so raw OCR characters (including O/0, I/1, B/8) are preserved without blind
substitution. Optional format- and position-validated slot normalization can be
enabled explicitly via ``OCRConfig.enable_slot_normalization``.
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Sequence, Tuple

# Conservative Indian registrations: two-letter state/UT, two RTO digits, a
# series, then the four-digit serial. Delhi's legacy one-digit RTO layout is kept.
_INDIAN_STANDARD = re.compile(r"^(?:[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}|DL\d[A-Z]{1,3}\d{4})$")
_INDIAN_STATE_CODES = frozenset({
    "AN", "AP", "AR", "AS", "BR", "CH", "CG", "DD", "DL", "DN", "GA",
    "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML",
    "MN", "MP", "MZ", "NL", "OD", "PB", "PY", "RJ", "SK", "TN", "TR",
    "TS", "UK", "UP", "WB",
})
# Bharat (BH) series: YY BH NNNN X(X), e.g. 22BH1234AA.
_INDIAN_BH = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")
# Valid Indian plate candidate pattern for safe extraction from prefix/suffix OCR noise.
_INDIAN_CANDIDATE = re.compile(r"(?:\d{2}BH\d{4}[A-Z]{1,2}|[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}|DL\d[A-Z]{1,3}\d{4})(?!\d)")

_DIGIT_FOR_LETTER = {
    "O": "0", "I": "1", "L": "1", "Q": "0", "Z": "2",
    "S": "5", "G": "6", "B": "8", "A": "4", "D": "0", "T": "7",
}
_LETTER_FOR_DIGIT = {
    "0": "O", "1": "I", "2": "Z", "5": "S",
    "6": "G", "8": "B", "4": "A", "7": "T",
}


@dataclass(frozen=True)
class TextFragment:
    """One text box returned by an OCR engine."""
    text: str
    confidence: float
    cx: float
    cy: float
    height: float


@dataclass(frozen=True)
class ProcessedText:
    raw: str
    normalized: str
    indian_format: bool


def _extract_unique_indian_plate(text: str) -> str:
    """Extract a single unambiguous Indian plate substring when surrounded by noise.

    If zero or multiple distinct valid Indian plate candidates are found, return
    ``text`` unchanged rather than guessing between competing plates.
    """
    if is_indian_format(text):
        return text
    valid = []
    seen = set()
    for match in _INDIAN_CANDIDATE.finditer(text):
        cand = match.group(0)
        if is_indian_format(cand) and cand not in seen:
            seen.add(cand)
            valid.append(cand)
    if len(valid) == 1:
        return valid[0]
    return text


def normalize_text(raw: str, *, allow_slot_correction: bool = False) -> str:
    """Upper-case, strip separators, and extract unambiguous Indian plate text.

    When ``allow_slot_correction`` is False (default), characters are never
    substituted (e.g. O/0, I/1, S/3 remain as emitted by OCR), while leading/
    trailing OCR noise around a single valid Indian plate (e.g. ``NO KA03NU7762``)
    is safely removed. When True, position-specific corrections are only kept if
    the resulting 10-character string passes ``is_indian_format`` validation.
    """
    text = _extract_unique_indian_plate("".join(ch for ch in (raw or "").upper() if ch.isalnum()))
    if not allow_slot_correction:
        return text

    # Standard 10-char Indian plate layout: AA DD LL DDDD.
    if len(text) == 10 and not is_indian_format(text):
        chars = list(text)
        for index in (0, 1, 4, 5):
            if chars[index] in _LETTER_FOR_DIGIT:
                chars[index] = _LETTER_FOR_DIGIT[chars[index]]
        for index in (2, 3, 6, 7, 8, 9):
            if chars[index] in _DIGIT_FOR_LETTER:
                chars[index] = _DIGIT_FOR_LETTER[chars[index]]
        candidate = "".join(chars)
        if is_indian_format(candidate):
            return candidate

    return text


def is_indian_format(normalized: str) -> bool:
    """Return true only for a conservative Indian registration pattern and prefix."""
    text = (normalized or "").upper()
    standard = bool(_INDIAN_STANDARD.fullmatch(text)
                    and text[:2] in _INDIAN_STATE_CODES)
    bharat = bool(_INDIAN_BH.fullmatch(text))
    return standard or bharat


def process_text(raw: str, *, allow_slot_correction: bool = False) -> ProcessedText:
    norm = normalize_text(raw, allow_slot_correction=allow_slot_correction)
    return ProcessedText(raw=raw, normalized=norm, indian_format=is_indian_format(norm))


def merge_fragments(fragments: Sequence[TextFragment]) -> Tuple[str, float]:
    """Join OCR boxes into reading order (top line first, left to right).

    Returns ``(raw_text, confidence)``; lines are separated by ``\\n`` in the raw text.
    Confidence is the mean weighted by alphanumeric length.
    """
    frags = [f for f in fragments if f.text and f.text.strip()]
    if not frags:
        return "", 0.0
    med_h = statistics.median(max(f.height, 1.0) for f in frags)
    ordered = sorted(frags, key=lambda f: f.cy)
    lines: list[list[TextFragment]] = []
    for frag in ordered:
        if lines:
            line_cy = sum(f.cy for f in lines[-1]) / len(lines[-1])
            if abs(frag.cy - line_cy) <= 0.6 * med_h:
                lines[-1].append(frag)
                continue
        lines.append([frag])
    raw_lines = [" ".join(f.text.strip() for f in sorted(line, key=lambda f: f.cx)) for line in lines]
    weights = [max(len(normalize_text(f.text)), 1) for f in frags]
    conf = sum(f.confidence * w for f, w in zip(frags, weights)) / sum(weights)
    return "\n".join(raw_lines), float(conf)
