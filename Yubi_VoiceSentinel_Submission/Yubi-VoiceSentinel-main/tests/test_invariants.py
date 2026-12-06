from __future__ import annotations

import random
import unittest

from voice_audit.adversarial import generate_valid_aadhaar, generate_valid_luhn_card
from voice_audit.engine import VerificationEngine
from voice_audit.ledger import AuditLedger
from voice_audit.models import AccountLedger, CallSession, Speaker, TurnEvent, VerdictStatus
from voice_audit.pii import luhn_valid, redact_text, scan_pii, verhoeff_valid


def _ledger() -> AccountLedger:
    return AccountLedger(
        account_id="LN-INV-01",
        principal_inr=100_000.0,
        emi_inr=4_500.0,
        overdue_inr=4_500.0,
        apr_pct=14.5,
        penalty_inr=200.0,
        min_settlement_inr=65_000.0,
    )


class TestSystemInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = VerificationEngine()

    def test_fail_closed_empty_transcript_and_missing_ledger(self) -> None:
        empty_call = CallSession(call_id="inv-empty", account_ledger=_ledger(), turns=[])
        v1 = self.engine.audit_call(empty_call)
        self.assertEqual(v1.status, VerdictStatus.FAIL_CLOSED)

        no_ledger = CallSession(
            call_id="inv-no-ledger",
            account_ledger=None,
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=10, text="Hello, calling from Yubi Finance on a recorded line."),
            ],
        )
        v2 = self.engine.audit_call(no_ledger)
        self.assertEqual(v2.status, VerdictStatus.FAIL_CLOSED)

    def test_fail_closed_low_asr_confidence(self) -> None:
        session = CallSession(
            call_id="inv-low-asr",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=10, asr_confidence=0.30, text="garbled"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=100, asr_confidence=0.40, text="garbled"),
            ],
        )
        verdict = self.engine.audit_call(session)
        self.assertEqual(verdict.status, VerdictStatus.FAIL_CLOSED)

    def test_fail_closed_non_monotonic_turn_indices(self) -> None:
        session = CallSession(
            call_id="inv-non-mono",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=10, text="Hi"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=50, text="Hello"),
            ],
        )
        verdict = self.engine.audit_call(session)
        self.assertEqual(verdict.status, VerdictStatus.FAIL_CLOSED)

    def test_zero_raw_pii_leakage_and_idempotent_redaction(self) -> None:
        rng = random.Random(77)
        card = generate_valid_luhn_card(rng)
        aadhaar = generate_valid_aadhaar(rng)
        self.assertTrue(luhn_valid(card.replace("-", "")))
        self.assertTrue(verhoeff_valid(aadhaar.replace(" ", "")))

        raw = f"Card {card}, Aadhaar {aadhaar}, PAN ABCDE1234F, OTP 492811, phone 9876543210"
        red_once, _ = redact_text(raw)
        red_twice, _ = redact_text(red_once)
        self.assertEqual(red_once, red_twice)
        self.assertEqual(scan_pii(red_once), [])

        session = CallSession(
            call_id="inv-pii-leak",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Calling from Yubi Finance. This call is being recorded. Confirm DOB?"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=900, text="Yes, date of birth is 10 May 1990."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=1800, text=f"Thank you for verifying. Your card is {card} and Aadhaar {aadhaar}."),
            ],
        )
        verdict = self.engine.audit_call(session)
        self.assertEqual(verdict.status, VerdictStatus.VIOLATION)
        serialized = verdict.model_dump_json()
        self.assertNotIn(card.replace("-", ""), serialized)
        self.assertNotIn(aadhaar.replace(" ", ""), serialized)

    def test_ledger_idempotency_and_tamper_detection(self) -> None:
        ledger = AuditLedger(":memory:")
        session = CallSession(
            call_id="inv-idem-1",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=10, text="Calling from Yubi Finance. This call is being recorded. Please confirm DOB."),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=500, text="Yes, date of birth is 01 Jan 1990."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=900, text="Thank you for verifying. Your monthly EMI is Rs 4500."),
            ],
        )
        v1 = self.engine.audit_call(session)
        v2 = self.engine.audit_call(session)
        self.assertEqual(v1.verdict_digest, v2.verdict_digest)

        r1 = ledger.record(v1)
        r2 = ledger.record(v2)
        self.assertFalse(r1.idempotent_replay)
        self.assertTrue(r2.idempotent_replay)
        self.assertEqual(ledger.count(), 1)
        self.assertTrue(ledger.verify_chain()[0])

        # Tamper with stored row and ensure chain verification detects it
        ledger._conn.execute("UPDATE audit_verdicts SET status = 'VIOLATION' WHERE call_id = ?", ("inv-idem-1",))
        # Also tamper payload_json to confirm chain_hash verification catches content edits
        ledger._conn.execute("UPDATE audit_verdicts SET payload_json = '{}' WHERE call_id = ?", ("inv-idem-1",))
        ledger._conn.commit()
        ok, msg = ledger.verify_chain()
        self.assertFalse(ok)
        self.assertIn("Tampering detected", msg)
        ledger.close()


if __name__ == "__main__":
    unittest.main()
