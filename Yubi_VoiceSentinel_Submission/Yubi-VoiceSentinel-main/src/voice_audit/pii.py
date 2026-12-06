from __future__ import annotations

import re
from dataclasses import dataclass

from voice_audit.normalize import strip_invisible_and_homoglyphs

# Verhoeff tables for Aadhaar 12-digit checksum validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_AADHAAR_CANDIDATE_RE = re.compile(r"\b([2-9][0-9]{3}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4})\b")
_CARD_CANDIDATE_RE = re.compile(r"\b([3-6][0-9]{3}(?:[\s\-]?[0-9]{4}){2,3}(?:[\s\-]?[0-9]{1,3})?)\b")
_PHONE_RE = re.compile(r"(?:\+91[\s\-]?)?\b([6-9][0-9]{9})\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_OTP_RE = re.compile(r"\b(?:otp|one[\s\-]?time\s+password|verification\s+code|cvv|pin)\s*(?:is|:|=)?\s*([0-9]{3,6})\b", re.IGNORECASE)
_BANK_ACCT_RE = re.compile(
    r"\b(?:account\s*(?:number|no\.?|#)|a/c\s*(?:no\.?)?)\s*(?:is|:|=)?\s*([0-9]{9,18})\b",
    re.IGNORECASE,
)


def verhoeff_valid(digits: str) -> bool:
    if len(digits) != 12 or not digits.isdigit() or digits[0] in {"0", "1"}:
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class PIIFinding:
    pii_type: str
    start: int
    end: int
    masked_preview: str


def scan_pii(text: str, *, _precleaned: bool = False) -> list[PIIFinding]:
    """Detect sensitive PII/PCI-DSS entities using structural grammars & checksums."""
    cleaned = text if _precleaned else strip_invisible_and_homoglyphs(text)
    if not cleaned:
        return []
    findings: list[PIIFinding] = []

    for m in _PAN_RE.finditer(cleaned):
        findings.append(PIIFinding("PAN", m.start(), m.end(), "[REDACTED:PAN]"))

    for m in _IFSC_RE.finditer(cleaned):
        findings.append(PIIFinding("IFSC", m.start(), m.end(), "[REDACTED:IFSC]"))

    for m in _CARD_CANDIDATE_RE.finditer(cleaned):
        digits = re.sub(r"[\s\-]", "", m.group(1))
        if luhn_valid(digits):
            findings.append(PIIFinding("CARD_NUMBER", m.start(1), m.end(1), "[REDACTED:CARD_NUMBER]"))

    for m in _AADHAAR_CANDIDATE_RE.finditer(cleaned):
        digits = re.sub(r"[\s\-]", "", m.group(1))
        if verhoeff_valid(digits):
            findings.append(PIIFinding("AADHAAR", m.start(1), m.end(1), "[REDACTED:AADHAAR]"))

    for m in _OTP_RE.finditer(cleaned):
        label = "CVV" if "cvv" in m.group(0).lower() else "OTP"
        findings.append(PIIFinding(label, m.start(1), m.end(1), f"[REDACTED:{label}]"))

    for m in _BANK_ACCT_RE.finditer(cleaned):
        findings.append(PIIFinding("BANK_ACCOUNT", m.start(1), m.end(1), "[REDACTED:BANK_ACCOUNT]"))

    for m in _PHONE_RE.finditer(cleaned):
        findings.append(PIIFinding("PHONE", m.start(), m.end(), "[REDACTED:PHONE]"))

    for m in _EMAIL_RE.finditer(cleaned):
        findings.append(PIIFinding("EMAIL", m.start(), m.end(), "[REDACTED:EMAIL]"))

    # Deduplicate overlapping spans (keep longest / earliest)
    findings.sort(key=lambda f: (f.start, -(f.end - f.start)))
    merged: list[PIIFinding] = []
    last_end = -1
    for item in findings:
        if item.start >= last_end:
            merged.append(item)
            last_end = item.end
    return merged


def redact_text(text: str) -> tuple[str, list[PIIFinding]]:
    """Redact all detected PII spans cleanly and idempotently."""
    cleaned = strip_invisible_and_homoglyphs(text)
    findings = scan_pii(cleaned, _precleaned=True)
    if not findings:
        return cleaned, []
    parts: list[str] = []
    cursor = 0
    for f in findings:
        parts.append(cleaned[cursor:f.start])
        parts.append(f.masked_preview)
        cursor = f.end
    parts.append(cleaned[cursor:])
    return "".join(parts), findings
