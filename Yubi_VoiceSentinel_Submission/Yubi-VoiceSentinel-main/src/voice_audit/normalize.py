from __future__ import annotations

import re
import unicodedata

# Cyrillic / Greek / mathematical lookalike characters commonly used in adversarial evasion
_HOMOGLYPH_MAP: dict[str, str] = {
    "\u0430": "a", "\u0410": "A",
    "\u0435": "e", "\u0415": "E",
    "\u0456": "i", "\u0406": "I",
    "\u043e": "o", "\u041e": "O",
    "\u0440": "p", "\u0420": "P",
    "\u0441": "c", "\u0421": "C",
    "\u0443": "y", "\u0423": "Y",
    "\u0445": "x", "\u0425": "X",
    "\u043a": "k", "\u041a": "K",
    "\u043c": "m", "\u041c": "M",
    "\u0442": "t", "\u0422": "T",
    "\u041d": "H", "\u043d": "h",
    "\u0412": "B",
    "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03bf": "o", "\u03c1": "p",
    "\u03ba": "k", "\u03c4": "t", "\u03c7": "x",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u00a0": " ",
}
_HOMOGLYPH_TRANS = str.maketrans(_HOMOGLYPH_MAP)

_LEET_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
    "!": "i",
})

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")
_SPACED_LETTERS_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z](?:[\s.\-_*]{1,2}[A-Za-z]){2,})(?![A-Za-z0-9])"
)
_MULTI_SPACE_RE = re.compile(r"\s+")
_MIXED_LEET_TOKEN_RE = re.compile(r"\b(?=[A-Za-z0-9@$!]*[A-Za-z])[A-Za-z0-9@$!]{3,}\b")


def strip_invisible_and_homoglyphs(text: str) -> str:
    """Remove zero-width obfuscation and fold NFKC + confusable homoglyphs."""
    if not text:
        return ""
    if text.isascii():
        return text
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = cleaned.translate(_HOMOGLYPH_TRANS)
    if cleaned.isascii():
        return cleaned
    # Remove remaining non-printable format chars
    return "".join(
        ch for ch in cleaned if unicodedata.category(ch) != "Cf"
    )


def _collapse_spaced(match: re.Match[str]) -> str:
    return re.sub(r"[\s.\-_*]+", "", match.group(0))


def _decode_mixed_leet(match: re.Match[str]) -> str:
    token = match.group(0)
    # Only translate tokens that contain letters AND leet characters (e.g. arr3st, p0lice)
    # Preserve standard financial/ID codes like INR, EMI, B2B, PAN, IFSC-style alphanums
    if any(ch in "013457@$!" for ch in token) and sum(c.isalpha() for c in token) >= 2:
        # Avoid corrupting things like 'rs500' or '12pm' or 'section420'
        if re.fullmatch(r"(?:rs|inr|emi|otp|pin|id|no)?\d+(?:k|m|cr|pm|am|st|nd|rd|th)?", token, re.I):
            return token
        return token.translate(_LEET_MAP)
    return token


def canonicalize_for_safety(text: str) -> str:
    """Canonicalize text for safety/temporal detection without destroying numeric tokens."""
    folded = strip_invisible_and_homoglyphs(text)
    de_spaced = _SPACED_LETTERS_RE.sub(_collapse_spaced, folded)
    de_leeted = _MIXED_LEET_TOKEN_RE.sub(_decode_mixed_leet, de_spaced)
    return _MULTI_SPACE_RE.sub(" ", de_leeted).strip().lower()
