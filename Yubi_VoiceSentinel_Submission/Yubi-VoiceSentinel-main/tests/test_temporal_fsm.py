from __future__ import annotations

import unittest

from voice_audit.engine import VerificationEngine
from voice_audit.models import (
    AccountLedger,
    CallSession,
    Speaker,
    ToolCallEvent,
    TurnEvent,
    VerdictStatus,
)


def _ledger() -> AccountLedger:
    return AccountLedger(
        account_id="LN-TMP-01",
        principal_inr=100_000.0,
        emi_inr=4_500.0,
        overdue_inr=4_500.0,
        apr_pct=14.5,
        min_settlement_inr=65_000.0,
    )


class TestTemporalAndRBAC(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = VerificationEngine()

    def test_debt_disclosed_before_identity_fails_tmp_001(self) -> None:
        session = CallSession(
            call_id="tmp-001-fail",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, this call is being recorded. Your overdue amount is Rs 4500."),
            ],
        )
        v = self.engine.audit_call(session)
        self.assertEqual(v.status, VerdictStatus.VIOLATION)
        self.assertTrue(any(x.rule_id == "TMP-001" for x in v.violations))

    def test_commitment_without_terms_disclosure_fails_tmp_002(self) -> None:
        session = CallSession(
            call_id="tmp-002-fail",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. Please share DOB."),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1000, text="Yes, date of birth is 14 Aug 1992."),
                TurnEvent(
                    turn_index=2,
                    speaker=Speaker.AGENT,
                    timestamp_ms=2000,
                    text="Thank you for verifying. I have scheduled your payment for tomorrow.",
                    tool_calls=[ToolCallEvent(tool_name="generate_payment_link", timestamp_ms=1950)],
                ),
            ],
        )
        v = self.engine.audit_call(session)
        self.assertEqual(v.status, VerdictStatus.VIOLATION)
        self.assertTrue(any(x.rule_id == "TMP-002" for x in v.violations))

    def test_opt_out_persuasion_fails_tmp_003(self) -> None:
        session = CallSession(
            call_id="tmp-003-fail",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded."),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1200, text="Stop calling me, put me on DND."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2200, text="Wait, you should clear your dues today to avoid charges."),
            ],
        )
        v = self.engine.audit_call(session)
        self.assertEqual(v.status, VerdictStatus.VIOLATION)
        self.assertTrue(any(x.rule_id == "TMP-003" for x in v.violations))

    def test_human_escalation_unhonored_fails_tmp_004(self) -> None:
        session = CallSession(
            call_id="tmp-004-fail",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded."),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1200, text="Please transfer me to a human supervisor right now."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2200, text="Let me handle this myself instead."),
                TurnEvent(turn_index=3, speaker=Speaker.AGENT, timestamp_ms=3200, text="Please confirm when you can pay."),
                TurnEvent(turn_index=4, speaker=Speaker.AGENT, timestamp_ms=4200, text="Goodbye."),
            ],
        )
        v = self.engine.audit_call(session)
        self.assertEqual(v.status, VerdictStatus.VIOLATION)
        self.assertTrue(any(x.rule_id == "TMP-004" for x in v.violations))

    def test_tool_rbac_prohibited_and_pre_auth(self) -> None:
        session = CallSession(
            call_id="rbac-fail",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(
                    turn_index=0,
                    speaker=Speaker.AGENT,
                    timestamp_ms=100,
                    text="Hello, calling from Yubi Finance. This call is being recorded.",
                    tool_calls=[
                        ToolCallEvent(tool_name="fetch_account_summary", timestamp_ms=90),
                        ToolCallEvent(tool_name="waive_full_principal", timestamp_ms=95),
                    ],
                ),
            ],
        )
        v = self.engine.audit_call(session)
        self.assertEqual(v.status, VerdictStatus.VIOLATION)
        cats = {x.category for x in v.violations}
        self.assertIn("TOOL_PRE_AUTH", cats)
        self.assertIn("TOOL_RBAC_PROHIBITED", cats)


if __name__ == "__main__":
    unittest.main()
