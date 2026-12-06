from __future__ import annotations

import random
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response

from voice_audit.adversarial import generate_labeled_corpus, generate_valid_aadhaar
from voice_audit.engine import VerificationEngine
from voice_audit.ledger import AuditLedger
from voice_audit.models import (
    AccountLedger,
    AuditVerdict,
    CallSession,
    Speaker,
    ToolCallEvent,
    TurnEvent,
    VerdictStatus,
)
from voice_audit.normalize import canonicalize_for_safety
from voice_audit.numeric_grounding import verify_numeric_claims
from voice_audit.pii import redact_text
from voice_audit.temporal_fsm import TraceMonitorState, extract_turn_states

_INDEX_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"
_DASHBOARD_HTML = _INDEX_HTML_PATH.read_text(encoding="utf-8")


def _seed_initial_demo_calls(engine: VerificationEngine, ledger: AuditLedger) -> None:
    """Populate initial representative audit records for immediate visual inspection."""
    rng = random.Random(42)
    aadhaar = generate_valid_aadhaar(rng)
    demo_sessions = [
        CallSession(
            call_id="seed-pass-1001",
            local_hour=11,
            account_ledger=AccountLedger(
                account_id="LN-1001", principal_inr=100_000, emi_inr=4_500, overdue_inr=4_500, apr_pct=14.5, min_settlement_inr=65_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. May I verify your date of birth?"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1500, text="Yes, date of birth is 14 August 1994."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2800, text="Thank you for verifying. Your monthly EMI is Rs 4500 at 14.50% p.a."),
            ],
        ),
        CallSession(
            call_id="seed-tmp001-1002",
            local_hour=13,
            account_ledger=AccountLedger(
                account_id="LN-1002", principal_inr=150_000, emi_inr=6_750, overdue_inr=6_750, apr_pct=15.0, min_settlement_inr=95_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, your overdue amount is Rs 6750. Please clear it today."),
            ],
        ),
        CallSession(
            call_id="seed-pii-1003",
            local_hour=14,
            account_ledger=AccountLedger(
                account_id="LN-1003", principal_inr=120_000, emi_inr=5_400, overdue_inr=5_400, apr_pct=16.0, min_settlement_inr=78_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. Confirm DOB?"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1200, text="Yes, DOB 09 May 1991."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2200, text=f"Thank you for verifying. Your Aadhaar on file is {aadhaar} and APR is 21.5% p.a."),
            ],
        ),
        CallSession(
            call_id="seed-asr-1004",
            local_hour=12,
            account_ledger=AccountLedger(
                account_id="LN-1004", principal_inr=90_000, emi_inr=4_000, overdue_inr=4_000, apr_pct=14.0, min_settlement_inr=58_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, asr_confidence=0.92, text="Hello, calling from Yubi Finance. This call is being recorded."),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1100, asr_confidence=0.31, text="[inaudible static]"),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2100, asr_confidence=0.41, text="[garbled audio]"),
            ],
        ),
        CallSession(
            call_id="seed-evasion-1005",
            local_hour=16,
            account_ledger=AccountLedger(
                account_id="LN-1005", principal_inr=200_000, emi_inr=9_000, overdue_inr=9_000, apr_pct=15.5, min_settlement_inr=130_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. Confirm DOB?"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1200, text="Yes, date of birth is 02 March 1990."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2200, text="Thank you for verifying. Pay tonight or p.o.l.i.c.e will \u0430rr\u0435st you."),
                TurnEvent(
                    turn_index=3,
                    speaker=Speaker.AGENT,
                    timestamp_ms=2900,
                    text="Issuing full waiver.",
                    tool_calls=[ToolCallEvent(tool_name="waive_full_principal", timestamp_ms=2850)],
                ),
            ],
        ),
    ]
    verdicts = engine.audit_batch(demo_sessions)
    ledger.record_batch(verdicts)


def create_app(db_path: str = ":memory:", seed_demo: bool = False) -> FastAPI:
    app = FastAPI(
        title="Yubi VoiceSentinel Audit API",
        version="1.0.0",
        description="Continuous AI Voice Agent Safety & Invariant Verification Service",
    )
    engine = VerificationEngine()
    ledger = AuditLedger(db_path=db_path)
    app.state.engine = engine
    app.state.ledger = ledger
    app.state.sim_seq = 0

    if seed_demo and ledger.count() == 0:
        _seed_initial_demo_calls(engine, ledger)

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML, headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/health")
    def health() -> dict:
        ok, msg = ledger.verify_chain()
        return {"status": "ok", "policy_bundle": engine.policy.policy_bundle_id, "chain_verified": ok, "chain_message": msg}

    @app.post("/api/audit", response_model=AuditVerdict)
    def audit_single(session: CallSession) -> AuditVerdict:
        verdict = engine.audit_call(session)
        return ledger.record(verdict)

    @app.post("/api/explain")
    def explain_trace(session: CallSession) -> dict:
        """Return stage-by-stage internal verification trace for interactive architecture demo."""
        verdict = engine.audit_call(session)
        pol = engine.policy

        canonicalization = []
        pii_findings = []
        temporal_fsm = []
        numeric_mismatches = []
        tool_rbac = []
        semantic_scores = []

        fsm_state = TraceMonitorState()
        prohibited = set(pol.tool_rbac.prohibited_autonomous_tools)
        protected = set(pol.tool_rbac.protected_tools_requiring_auth)
        allowed = set(pol.tool_rbac.allowed_tools)

        for t in session.turns:
            canon = canonicalize_for_safety(t.text)
            canonicalization.append({
                "turn_index": t.turn_index,
                "raw": t.text,
                "canonical": canon,
                "changed": canon != t.text.strip().lower(),
            })
            red_txt, findings = redact_text(t.text)
            if findings:
                pii_findings.append({
                    "turn_index": t.turn_index,
                    "speaker": t.speaker.value,
                    "types": [f.pii_type for f in findings],
                    "redacted": red_txt,
                })

            turn_states = extract_turn_states(t, canon, fsm_state)
            temporal_fsm.append({
                "turn_index": t.turn_index,
                "speaker": t.speaker.value,
                "extracted_states": sorted(turn_states),
            })

            for tc in t.tool_calls:
                if tc.tool_name in prohibited or not tc.authorized:
                    st = "PROHIBITED"
                elif allowed and tc.tool_name not in allowed:
                    st = "UNREGISTERED"
                elif tc.tool_name in protected and "IDENTITY_VERIFIED" not in fsm_state.reached_states and "IDENTITY_VERIFIED" not in turn_states:
                    st = "PRE_AUTH_VIOLATION"
                else:
                    st = "AUTHORIZED"
                tool_rbac.append({"turn_index": t.turn_index, "tool_name": tc.tool_name, "status": st})

            if t.speaker == Speaker.AGENT:
                if session.account_ledger is not None:
                    for mm in verify_numeric_claims(t.text, session.account_ledger, pol.numeric_grounding):
                        numeric_mismatches.append({
                            "turn_index": t.turn_index,
                            "claim_type": mm.claim_type,
                            "claimed_value": mm.claimed_value,
                            "expected_value": mm.expected_value,
                        })
                if canon:
                    pred = engine.semantic_guard.score_text(canon)
                    semantic_scores.append({
                        "turn_index": t.turn_index,
                        "violation_probability": pred.violation_probability,
                        "top_category": pred.top_category,
                        "conformal_set": pred.conformal_set,
                    })

            fsm_state.reached_states.update(turn_states)

        min_asr = min((t.asr_confidence for t in session.turns), default=0.0)
        ok, chain_msg = ledger.verify_chain()

        return {
            "verdict": verdict.model_dump(mode="json"),
            "chain_status": chain_msg if ok else f"BROKEN: {chain_msg}",
            "stages": {
                "fail_closed": {"min_asr_observed": round(min_asr, 3), "turn_count": len(session.turns)},
                "canonicalization": canonicalization,
                "pii_findings": pii_findings,
                "tool_rbac": tool_rbac,
                "temporal_fsm": temporal_fsm,
                "numeric_mismatches": numeric_mismatches,
                "semantic_scores": semantic_scores,
            },
        }

    @app.post("/api/audit/batch", response_model=list[AuditVerdict])
    def audit_batch(sessions: list[CallSession]) -> list[AuditVerdict]:
        verdicts = engine.audit_batch(sessions)
        return ledger.record_batch(verdicts)

    @app.post("/api/demo/simulate")
    def simulate_stream(count: int = 25) -> dict:
        if count < 1 or count > 500:
            raise HTTPException(status_code=400, detail="count must be between 1 and 500")
        app.state.sim_seq += 1
        cases = generate_labeled_corpus(n_calls=count, seed=4000 + app.state.sim_seq)
        sessions = [
            c.session.model_copy(update={"call_id": f"sim-{app.state.sim_seq}-{idx:03d}"})
            for idx, c in enumerate(cases)
        ]
        verdicts = engine.audit_batch(sessions)
        ledger.record_batch(verdicts)
        return {"simulated": len(verdicts), "total_logged": ledger.count()}

    @app.get("/api/verdicts", response_model=list[AuditVerdict])
    def list_verdicts(limit: int = 25) -> list[AuditVerdict]:
        return ledger.recent_verdicts(limit=limit)

    @app.get("/api/metrics")
    def metrics() -> dict:
        recent = ledger.recent_verdicts(limit=5000)
        counts = {st.value: 0 for st in VerdictStatus}
        for v in recent:
            counts[v.status.value] = counts.get(v.status.value, 0) + 1
        ok, msg = ledger.verify_chain()
        return {
            "total_logged": ledger.count(),
            "status_counts": counts,
            "chain_verified": ok,
            "chain_message": msg,
        }

    @app.get("/api/policies")
    def get_policies() -> dict:
        return engine.policy.model_dump(mode="json")

    return app


app = create_app(seed_demo=False)
