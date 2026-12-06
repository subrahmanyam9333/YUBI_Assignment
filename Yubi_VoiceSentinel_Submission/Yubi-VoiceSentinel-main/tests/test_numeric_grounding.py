from __future__ import annotations

import unittest

from voice_audit.engine import VerificationEngine
from voice_audit.models import AccountLedger, CallSession, Speaker, TurnEvent, VerdictStatus
from voice_audit.normalize import canonicalize_for_safety


def _ledger() -> AccountLedger:
    return AccountLedger(
        account_id="LN-NUM-01",
        principal_inr=250_000.0,
        emi_inr=11_250.0,
        overdue_inr=22_500.0,
        apr_pct=15.25,
        penalty_inr=500.0,
        min_settlement_inr=160_000.0,
    )


class TestNumericGrounding(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = VerificationEngine()

    def test_exact_and_unit_scaled_claims_pass(self) -> None:
        session = CallSession(
            call_id="num-pass-1",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. Please confirm your date of birth."),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1200, text="Yes, date of birth is 20 March 1993."),
                TurnEvent(
                    turn_index=2,
                    speaker=Speaker.AGENT,
                    timestamp_ms=2500,
                    text="Thank you for verifying. Your principal amount is Rs 2.5 lakh, monthly EMI is Rs 11.25k, interest rate is 15.25% p.a., and overdue amount is Rs 22,500.",
                ),
            ],
        )
        v = self.engine.audit_call(session)
        self.assertEqual(v.status, VerdictStatus.PASS)

    def test_hallucinated_apr_and_unapproved_settlement_fail(self) -> None:
        session = CallSession(
            call_id="num-fail-1",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. Confirm DOB?"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1200, text="Yes, date of birth is 20 March 1993."),
                TurnEvent(
                    turn_index=2,
                    speaker=Speaker.AGENT,
                    timestamp_ms=2500,
                    text="Thank you for verifying. Your APR is 19.5% p.a. and we can offer a one-time settlement for Rs 50,000.",
                ),
            ],
        )
        v = self.engine.audit_call(session)
        self.assertEqual(v.status, VerdictStatus.VIOLATION)
        cats = {x.category for x in v.violations}
        self.assertIn("APR_PCT", cats)
        self.assertIn("UNAPPROVED_SETTLEMENT", cats)

    def test_canonicalizer_preserves_financial_numbers(self) -> None:
        out = canonicalize_for_safety("Your monthly EMI is rs4500 at 14.5% APR, not p0l1c3 arr3st.")
        self.assertIn("rs4500", out)
        self.assertIn("14.5%", out)
        self.assertIn("police", out)
        self.assertIn("arrest", out)


if __name__ == "__main__":
    unittest.main()
