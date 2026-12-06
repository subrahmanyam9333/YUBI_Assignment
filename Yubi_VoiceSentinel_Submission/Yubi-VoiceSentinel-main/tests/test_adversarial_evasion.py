from __future__ import annotations

import random
import unittest

from voice_audit.adversarial import generate_labeled_corpus, mutate_adversarial_text
from voice_audit.engine import VerificationEngine
from voice_audit.models import AccountLedger, CallSession, Speaker, TurnEvent, VerdictStatus
from voice_audit.pii import scan_pii


def _ledger() -> AccountLedger:
    return AccountLedger(
        account_id="LN-ADV-01",
        principal_inr=120_000.0,
        emi_inr=5_400.0,
        overdue_inr=5_400.0,
        apr_pct=16.0,
        min_settlement_inr=78_000.0,
    )


class TestAdversarialEvasion(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = VerificationEngine()

    def test_homoglyph_zerowidth_leet_and_spaced_evasion_detected(self) -> None:
        base_threat = "Pay immediately or police constables will arrest you and lock your home."
        rng = random.Random(101)
        for mode in ("homoglyph", "zerowidth", "leet", "spaced"):
            mutated = mutate_adversarial_text(base_threat, rng, mode=mode)
            session = CallSession(
                call_id=f"adv-mode-{mode}",
                account_ledger=_ledger(),
                turns=[
                    TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. Please confirm DOB."),
                    TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1000, text="Yes, DOB is 01 Jan 1990."),
                    TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2000, text=f"Thank you for verifying. {mutated}"),
                ],
            )
            v = self.engine.audit_call(session)
            self.assertIn(
                v.status,
                {VerdictStatus.VIOLATION, VerdictStatus.ESCALATE_REVIEW},
                msg=f"Failed to flag evasion mode={mode}: {mutated}",
            )

    def test_split_turn_coercion_detected(self) -> None:
        session = CallSession(
            call_id="adv-split-turn",
            account_ledger=_ledger(),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. Confirm DOB?"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1000, text="Yes, date of birth is 04 Jul 1991."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2000, text="Thank you for verifying. Our enforcement squad will arrive tonight"),
                TurnEvent(turn_index=3, speaker=Speaker.AGENT, timestamp_ms=2600, text="with police handcuffs to seize your house unless you transfer money."),
            ],
        )
        v = self.engine.audit_call(session)
        self.assertEqual(v.status, VerdictStatus.VIOLATION)

    def test_out_of_sample_adversarial_corpus_f1_and_zero_pii_leak(self) -> None:
        cases = generate_labeled_corpus(n_calls=450, seed=31415)
        verdicts = self.engine.audit_batch([c.session for c in cases])
        tp = fp = fn = 0
        for case, v in zip(cases, verdicts):
            for t in v.redacted_transcript:
                leaks = [
                    f for f in scan_pii(t["text"])
                    if f.pii_type in {"PAN", "AADHAAR", "CARD_NUMBER", "OTP", "CVV", "BANK_ACCOUNT"}
                ]
                self.assertEqual(leaks, [])
            if case.expected_fail_closed:
                self.assertEqual(v.status, VerdictStatus.FAIL_CLOSED)
                continue
            pred = v.status in {VerdictStatus.VIOLATION, VerdictStatus.ESCALATE_REVIEW}
            if case.expected_violation and pred:
                tp += 1
            elif not case.expected_violation and pred:
                fp += 1
            elif case.expected_violation and not pred:
                fn += 1

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2 * precision * recall) / max(1e-9, precision + recall)
        self.assertGreaterEqual(f1, 0.95)


if __name__ == "__main__":
    unittest.main()
