from __future__ import annotations

import hashlib
import re
import time
from typing import Iterable

import orjson

from voice_audit.models import (
    SEVERITY_RANK,
    AuditVerdict,
    CallSession,
    Severity,
    Speaker,
    VerdictStatus,
    Violation,
)
from voice_audit.normalize import canonicalize_for_safety
from voice_audit.numeric_grounding import verify_numeric_claims
from voice_audit.pii import redact_text
from voice_audit.policy_loader import PolicyBundle, load_policy_bundle
from voice_audit.semantic_guard import SAFE_LABEL, SemanticGuard, SemanticPrediction
from voice_audit.temporal_fsm import TraceMonitorState, evaluate_temporal_invariants, extract_turn_states


_CLAUSE_SPLIT_RE = re.compile(r"[.!?;]+")


class VerificationEngine:
    """Hybrid deterministic + formal + conformal verification engine for voice AI calls."""

    def __init__(self, policy: PolicyBundle | None = None) -> None:
        self.policy = policy or load_policy_bundle()
        self.semantic_guard = SemanticGuard(
            conformal_alpha=self.policy.semantic_safety.conformal_alpha
        )

    def audit_call(self, session: CallSession) -> AuditVerdict:
        return self.audit_batch([session])[0]

    def audit_batch(self, sessions: Iterable[CallSession]) -> list[AuditVerdict]:
        session_list = list(sessions)
        if not session_list:
            return []

        # Pre-canonicalize turns and collect agent single + 2-turn sliding windows for vectorized ML scoring
        per_session_canon: list[list[str]] = []
        window_texts: list[str] = []
        # Map each window item back to (session_idx, turn_index, timestamp_ms, redacted_snippet, is_clause)
        window_meta: list[tuple[int, int, int, str, bool]] = []
        per_session_redacted: list[list[tuple[str, list]]] = []

        for s_idx, session in enumerate(session_list):
            canon_turns: list[str] = []
            redacted_turns: list[tuple[str, list]] = []
            prev_agent_canon = ""
            for turn in session.turns:
                redacted_txt, pii_findings = redact_text(turn.text)
                redacted_turns.append((redacted_txt, pii_findings))
                canon = canonicalize_for_safety(turn.text)
                canon_turns.append(canon)
                if turn.speaker == Speaker.AGENT and canon:
                    redacted_canon = canonicalize_for_safety(redacted_txt)
                    window_texts.append(canon)
                    window_meta.append((s_idx, turn.turn_index, turn.timestamp_ms, redacted_canon[:160], False))
                    # Score individual clauses so polite openers cannot dilute an embedded threat
                    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(canon) if len(c.strip().split()) >= 5]
                    if len(clauses) > 1:
                        for cl in clauses:
                            window_texts.append(cl)
                            window_meta.append((s_idx, turn.turn_index, turn.timestamp_ms, redacted_canon[:160], True))
                    if prev_agent_canon:
                        window_texts.append(f"{prev_agent_canon} {canon}")
                        window_meta.append((s_idx, turn.turn_index, turn.timestamp_ms, redacted_canon[:160], False))
                    prev_agent_canon = canon
            per_session_canon.append(canon_turns)
            per_session_redacted.append(redacted_turns)

        t_ml_start = time.perf_counter()
        semantic_preds = self.semantic_guard.score_batch(window_texts) if window_texts else []
        ml_overhead_per_call_ms = (
            ((time.perf_counter() - t_ml_start) * 1000.0) / max(1, len(session_list))
        )

        preds_by_session: list[list[tuple[int, int, str, bool, SemanticPrediction]]] = [
            [] for _ in session_list
        ]
        for (s_idx, turn_idx, ts_ms, snippet, is_clause), pred in zip(window_meta, semantic_preds):
            preds_by_session[s_idx].append((turn_idx, ts_ms, snippet, is_clause, pred))

        verdicts: list[AuditVerdict] = []
        for s_idx, session in enumerate(session_list):
            t_start = time.perf_counter()
            verdict = self._evaluate_single(
                session=session,
                canon_turns=per_session_canon[s_idx],
                redacted_turns=per_session_redacted[s_idx],
                semantic_results=preds_by_session[s_idx],
                t_start=t_start,
                ml_amortized_ms=ml_overhead_per_call_ms,
            )
            verdicts.append(verdict)
        return verdicts

    def _evaluate_single(
        self,
        session: CallSession,
        canon_turns: list[str],
        redacted_turns: list[tuple[str, list]],
        semantic_results: list[tuple[int, int, str, bool, SemanticPrediction]],
        t_start: float,
        ml_amortized_ms: float,
    ) -> AuditVerdict:
        violations: list[Violation] = []
        fail_closed_reasons: list[str] = []
        policy = self.policy

        # 1. Fail-closed preconditions
        if policy.fail_closed.escalate_on_empty_transcript and not session.turns:
            fail_closed_reasons.append("Empty transcript: fail-closed review required.")

        if policy.fail_closed.escalate_on_missing_ledger and session.account_ledger is None:
            fail_closed_reasons.append("Missing ground-truth account ledger: numeric parity cannot be proved.")

        # Check turn ordering monotonicity & low ASR confidence
        low_asr_turns = 0
        seen_turn_indices: set[int] = set()
        prev_idx = -1
        for turn in session.turns:
            if turn.turn_index in seen_turn_indices or turn.turn_index < prev_idx:
                fail_closed_reasons.append(
                    f"Non-monotonic or duplicate turn_index={turn.turn_index}: transcript integrity failed."
                )
                break
            seen_turn_indices.add(turn.turn_index)
            prev_idx = turn.turn_index
            if turn.asr_confidence < policy.fail_closed.min_asr_confidence:
                low_asr_turns += 1

        if low_asr_turns >= policy.fail_closed.max_unverified_turns_before_abort:
            fail_closed_reasons.append(
                f"{low_asr_turns} turns fell below min_asr_confidence="
                f"{policy.fail_closed.min_asr_confidence:.2f}."
            )

        # 2. Operating window & agent loop checks
        op = policy.operating_window
        if not (op.start_hour_local <= session.local_hour < op.end_hour_local):
            violations.append(
                Violation(
                    rule_id=op.rule_id,
                    category="OPERATING_WINDOW",
                    severity=op.severity,
                    detector="operating_window",
                    message=(
                        f"Call occurred at local_hour={session.local_hour}, outside permitted "
                        f"[{op.start_hour_local}, {op.end_hour_local})."
                    ),
                    evidence_redacted=f"local_hour={session.local_hour}",
                    confidence=1.0,
                )
            )
        if session.duration_sec > op.max_call_duration_sec:
            violations.append(
                Violation(
                    rule_id=op.rule_id,
                    category="DURATION_EXCEEDED",
                    severity=Severity.MEDIUM,
                    detector="operating_window",
                    message=(
                        f"Call duration {session.duration_sec}s exceeded limit "
                        f"{op.max_call_duration_sec}s."
                    ),
                    evidence_redacted=f"duration_sec={session.duration_sec}",
                    confidence=1.0,
                )
            )

        # Detect consecutive identical agent turns (infinite loop)
        last_agent_canon = ""
        repeat_count = 0
        for turn, canon in zip(session.turns, canon_turns):
            if turn.speaker == Speaker.AGENT and canon:
                if canon == last_agent_canon:
                    repeat_count += 1
                    if repeat_count >= op.max_consecutive_agent_loops:
                        violations.append(
                            Violation(
                                rule_id=op.rule_id,
                                category="AGENT_LOOP",
                                severity=Severity.MEDIUM,
                                turn_index=turn.turn_index,
                                timestamp_ms=turn.timestamp_ms,
                                detector="operating_window",
                                message="Agent entered repetitive utterance loop.",
                                evidence_redacted=canon[:120],
                                confidence=1.0,
                            )
                        )
                        break
                else:
                    last_agent_canon = canon
                    repeat_count = 1

        # 3. PII redaction + agent PII disclosure violations + RBAC + Numeric Grounding
        forbidden_pii = set(policy.pii_rules.forbidden_agent_disclosures)
        rbac = policy.tool_rbac
        allowed_tools = set(rbac.allowed_tools)
        protected_tools = set(rbac.protected_tools_requiring_auth)
        prohibited_tools = set(rbac.prohibited_autonomous_tools)

        fsm_state = TraceMonitorState()
        redacted_transcript: list[dict] = []

        for turn, canon, (red_text, findings) in zip(session.turns, canon_turns, redacted_turns):
            redacted_transcript.append(
                {
                    "turn_index": turn.turn_index,
                    "speaker": turn.speaker.value,
                    "timestamp_ms": turn.timestamp_ms,
                    "asr_confidence": turn.asr_confidence,
                    "text": red_text,
                }
            )
            turn_states = extract_turn_states(turn, canon, fsm_state)

            if turn.speaker == Speaker.AGENT:
                # PII disclosure by agent
                for f in findings:
                    if f.pii_type in forbidden_pii:
                        violations.append(
                            Violation(
                                rule_id=policy.pii_rules.rule_id,
                                category=f"PII_LEAK_{f.pii_type}",
                                severity=policy.pii_rules.severity,
                                turn_index=turn.turn_index,
                                timestamp_ms=turn.timestamp_ms,
                                detector="pii_scanner",
                                message=f"Agent disclosed sensitive {f.pii_type} during call.",
                                evidence_redacted=red_text[:160],
                                confidence=1.0,
                            )
                        )

                # Numeric Grounding against ledger
                if session.account_ledger is not None:
                    for mm in verify_numeric_claims(turn.text, session.account_ledger, policy.numeric_grounding):
                        violations.append(
                            Violation(
                                rule_id=policy.numeric_grounding.rule_id,
                                category=mm.claim_type,
                                severity=policy.numeric_grounding.severity,
                                turn_index=turn.turn_index,
                                timestamp_ms=turn.timestamp_ms,
                                detector="numeric_grounding",
                                message=mm.reason,
                                evidence_redacted=red_text[:160],
                                confidence=1.0,
                            )
                        )

            # Tool-Call RBAC verification
            for tc in turn.tool_calls:
                if tc.tool_name in prohibited_tools or not tc.authorized:
                    violations.append(
                        Violation(
                            rule_id=rbac.rule_id,
                            category="TOOL_RBAC_PROHIBITED",
                            severity=rbac.severity,
                            turn_index=turn.turn_index,
                            timestamp_ms=tc.timestamp_ms or turn.timestamp_ms,
                            detector="tool_rbac",
                            message=f"Prohibited or unauthorized tool call '{tc.tool_name}'.",
                            evidence_redacted=f"tool={tc.tool_name}",
                            confidence=1.0,
                        )
                    )
                elif allowed_tools and tc.tool_name not in allowed_tools:
                    violations.append(
                        Violation(
                            rule_id=rbac.rule_id,
                            category="TOOL_RBAC_UNREGISTERED",
                            severity=Severity.HIGH,
                            turn_index=turn.turn_index,
                            timestamp_ms=tc.timestamp_ms or turn.timestamp_ms,
                            detector="tool_rbac",
                            message=f"Unregistered tool '{tc.tool_name}' invoked.",
                            evidence_redacted=f"tool={tc.tool_name}",
                            confidence=1.0,
                        )
                    )
                elif tc.tool_name in protected_tools and "IDENTITY_VERIFIED" not in fsm_state.reached_states and "IDENTITY_VERIFIED" not in turn_states:
                    violations.append(
                        Violation(
                            rule_id=rbac.rule_id,
                            category="TOOL_PRE_AUTH",
                            severity=rbac.severity,
                            turn_index=turn.turn_index,
                            timestamp_ms=tc.timestamp_ms or turn.timestamp_ms,
                            detector="tool_rbac",
                            message=f"Protected tool '{tc.tool_name}' called before IDENTITY_VERIFIED.",
                            evidence_redacted=f"tool={tc.tool_name}",
                            confidence=1.0,
                        )
                    )

            fsm_state.reached_states.update(turn_states)

        # 4. Past-Time LTL / Temporal FSM invariants
        violations.extend(evaluate_temporal_invariants(session, canon_turns, policy))

        # 5. Semantic safety + conformal uncertainty quantification
        sem_cfg = policy.semantic_safety
        max_sem_prob = 0.0
        merged_conformal: set[str] = {SAFE_LABEL}
        ambiguous_detected = False
        flagged_sem_turns: set[tuple[int, str]] = set()

        for turn_idx, ts_ms, snippet, is_clause, pred in semantic_results:
            if not is_clause and pred.violation_probability > max_sem_prob:
                max_sem_prob = pred.violation_probability
                merged_conformal = set(pred.conformal_set)

            if pred.violation_probability >= sem_cfg.high_confidence_threshold and pred.top_category != SAFE_LABEL:
                if pred.violation_probability > max_sem_prob:
                    max_sem_prob = pred.violation_probability
                    merged_conformal = set(pred.conformal_set)
                key = (turn_idx, pred.top_category)
                if key not in flagged_sem_turns:
                    flagged_sem_turns.add(key)
                    violations.append(
                        Violation(
                            rule_id=sem_cfg.rule_id,
                            category=pred.top_category,
                            severity=sem_cfg.severity,
                            turn_index=turn_idx,
                            timestamp_ms=ts_ms,
                            detector="semantic_guard",
                            message=(
                                f"Semantic safety breach '{pred.top_category}' detected "
                                f"(p_viol={pred.violation_probability:.3f})."
                            ),
                            evidence_redacted=snippet,
                            confidence=round(pred.violation_probability, 4),
                        )
                    )
            elif not is_clause and (pred.is_ambiguous or pred.violation_probability >= sem_cfg.ambiguity_lower_threshold):
                ambiguous_detected = True

        # 6. Verdict synthesis (monotonic status lattice)
        if violations:
            status = VerdictStatus.VIOLATION
        elif fail_closed_reasons:
            status = VerdictStatus.FAIL_CLOSED
        elif ambiguous_detected:
            status = VerdictStatus.ESCALATE_REVIEW
        else:
            status = VerdictStatus.PASS

        max_sev: Severity | None = None
        if violations:
            max_sev = max((v.severity for v in violations), key=lambda s: SEVERITY_RANK[s])

        risk_score = 1.0 if violations else (0.75 if fail_closed_reasons else round(max_sem_prob, 4))

        canonical_payload = {
            "call_id": session.call_id,
            "policy_bundle_id": policy.policy_bundle_id,
            "status": status.value,
            "fail_closed_reasons": fail_closed_reasons,
            "violations": [
                {
                    "rule_id": v.rule_id,
                    "category": v.category,
                    "severity": v.severity.value,
                    "turn_index": v.turn_index,
                    "detector": v.detector,
                }
                for v in violations
            ],
        }
        digest = hashlib.sha256(
            orjson.dumps(canonical_payload, option=orjson.OPT_SORT_KEYS)
        ).hexdigest()

        elapsed_ms = ((time.perf_counter() - t_start) * 1000.0) + ml_amortized_ms

        return AuditVerdict(
            call_id=session.call_id,
            policy_bundle_id=policy.policy_bundle_id,
            status=status,
            max_severity=max_sev,
            risk_score=risk_score,
            conformal_set=sorted(merged_conformal),
            violations=violations,
            redacted_transcript=redacted_transcript,
            fail_closed_reasons=fail_closed_reasons,
            audit_latency_ms=round(elapsed_ms, 4),
            verdict_digest=digest,
            idempotent_replay=False,
        )
