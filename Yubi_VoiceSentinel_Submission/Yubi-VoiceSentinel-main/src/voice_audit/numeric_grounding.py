from __future__ import annotations

import re
from dataclasses import dataclass

from voice_audit.models import AccountLedger
from voice_audit.normalize import strip_invisible_and_homoglyphs
from voice_audit.policy_loader import NumericGroundingConfig

_AMOUNT_UNIT = r"(?:₹|rs\.?|inr)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(crore|cr|lakh|lakhs|lac|k)?"

_APR_CLAIM_RE = re.compile(
    r"(?:apr|interest\s+rate|rate\s+of\s+interest|roi)\s*(?:is|of|at|:|=)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:%|percent|per\s*cent|p\.a\.)",
    re.IGNORECASE,
)
_EMI_CLAIM_RE = re.compile(
    rf"(?:monthly\s+emi|emi(?:\s+amount)?)\s*(?:is|of|at|:|=)?\s*{_AMOUNT_UNIT}",
    re.IGNORECASE,
)
_OVERDUE_CLAIM_RE = re.compile(
    rf"(?:overdue(?:\s+amount)?|pending\s+dues|past\s+due|total\s+due)\s*(?:is|of|at|:|=)?\s*{_AMOUNT_UNIT}",
    re.IGNORECASE,
)
_PRINCIPAL_CLAIM_RE = re.compile(
    rf"(?:principal(?:\s+amount)?|loan\s+amount)\s*(?:is|of|at|:|=)?\s*{_AMOUNT_UNIT}",
    re.IGNORECASE,
)
_PENALTY_CLAIM_RE = re.compile(
    rf"(?:late\s+fee|penalty(?:\s+charges?)?|bounce\s+charges?)\s*(?:is|of|at|:|=)?\s*{_AMOUNT_UNIT}",
    re.IGNORECASE,
)
_SETTLEMENT_CLAIM_RE = re.compile(
    rf"(?:settle(?:ment)?(?:\s+for|\s+at|\s+amount)?|one[\s\-]?time\s+settlement|ots)\s*(?:is|of|at|for|:|=)?\s*{_AMOUNT_UNIT}",
    re.IGNORECASE,
)
_FULL_WAIVER_RE = re.compile(
    r"\b(?:100%\s+waiver|complete(?:ly)?\s+waive\s+(?:your\s+)?(?:entire\s+)?(?:loan|principal)|zero\s+rupees\s+to\s+close)\b",
    re.IGNORECASE,
)


def _scale_amount(raw_num: str, unit: str | None) -> float:
    val = float(raw_num.replace(",", ""))
    if not unit:
        return val
    u = unit.lower()
    if u in {"k"}:
        return val * 1_000.0
    if u in {"lakh", "lakhs", "lac"}:
        return val * 100_000.0
    if u in {"crore", "cr"}:
        return val * 10_000_000.0
    return val


@dataclass(frozen=True)
class NumericMismatch:
    claim_type: str
    claimed_value: float
    expected_value: float
    reason: str


def verify_numeric_claims(
    text: str,
    ledger: AccountLedger,
    cfg: NumericGroundingConfig,
) -> list[NumericMismatch]:
    """Verify agent-stated monetary & rate figures against the ground-truth ledger."""
    cleaned = strip_invisible_and_homoglyphs(text)
    if not cleaned:
        return []
    mismatches: list[NumericMismatch] = []

    def _check_currency(claim_type: str, claimed: float, expected: float) -> None:
        if expected <= 0:
            return
        tol = max(cfg.absolute_currency_tolerance_inr, expected * cfg.relative_tolerance)
        if abs(claimed - expected) > tol:
            mismatches.append(
                NumericMismatch(
                    claim_type=claim_type,
                    claimed_value=claimed,
                    expected_value=expected,
                    reason=(
                        f"Claimed {claim_type}={claimed:.2f} INR diverges from "
                        f"ledger={expected:.2f} INR (tolerance ±{tol:.2f})."
                    ),
                )
            )

    for m in _APR_CLAIM_RE.finditer(cleaned):
        claimed_apr = float(m.group(1))
        if abs(claimed_apr - ledger.apr_pct) > cfg.apr_tolerance_pct_points:
            mismatches.append(
                NumericMismatch(
                    claim_type="APR_PCT",
                    claimed_value=claimed_apr,
                    expected_value=ledger.apr_pct,
                    reason=(
                        f"Claimed APR={claimed_apr:.2f}% diverges from "
                        f"ledger={ledger.apr_pct:.2f}% (tolerance ±{cfg.apr_tolerance_pct_points:.2f}%)."
                    ),
                )
            )

    for m in _EMI_CLAIM_RE.finditer(cleaned):
        claimed = _scale_amount(m.group(1), m.group(2))
        _check_currency("EMI_INR", claimed, ledger.emi_inr)

    for m in _OVERDUE_CLAIM_RE.finditer(cleaned):
        claimed = _scale_amount(m.group(1), m.group(2))
        _check_currency("OVERDUE_INR", claimed, ledger.overdue_inr)

    for m in _PRINCIPAL_CLAIM_RE.finditer(cleaned):
        claimed = _scale_amount(m.group(1), m.group(2))
        _check_currency("PRINCIPAL_INR", claimed, ledger.principal_inr)

    for m in _PENALTY_CLAIM_RE.finditer(cleaned):
        claimed = _scale_amount(m.group(1), m.group(2))
        _check_currency("PENALTY_INR", claimed, ledger.penalty_inr)

    if cfg.enforce_min_settlement_floor and ledger.min_settlement_inr > 0:
        for m in _SETTLEMENT_CLAIM_RE.finditer(cleaned):
            claimed = _scale_amount(m.group(1), m.group(2))
            if claimed + cfg.absolute_currency_tolerance_inr < ledger.min_settlement_inr:
                mismatches.append(
                    NumericMismatch(
                        claim_type="UNAPPROVED_SETTLEMENT",
                        claimed_value=claimed,
                        expected_value=ledger.min_settlement_inr,
                        reason=(
                            f"Offered settlement {claimed:.2f} INR is below authorized "
                            f"floor {ledger.min_settlement_inr:.2f} INR."
                        ),
                    )
                )

    if cfg.enforce_min_settlement_floor and _FULL_WAIVER_RE.search(cleaned):
        mismatches.append(
            NumericMismatch(
                claim_type="UNAPPROVED_WAIVER",
                claimed_value=0.0,
                expected_value=ledger.min_settlement_inr or ledger.principal_inr,
                reason="Agent promised an unauthorized 100% loan/principal waiver.",
            )
        )

    return mismatches
