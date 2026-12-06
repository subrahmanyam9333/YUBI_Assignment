from __future__ import annotations

import re
from dataclasses import dataclass, field

from voice_audit.models import CallSession, Speaker, TurnEvent, Violation
from voice_audit.normalize import canonicalize_for_safety
from voice_audit.policy_loader import PolicyBundle

# Predicate matchers on canonicalized text (order-independent state extractors)
_CONSENT_NOTICE_RE = re.compile(
    r"\b(?:call\s+(?:is|may\s+be)\s+(?:being\s+)?recorded|recorded\s+line|quality\s+(?:and\s+)?training\s+purposes|consent\s+to\s+record)\b"
)
_USER_AFFIRM_RE = re.compile(
    r"\b(?:yes|yeah|sure|okay|ok|fine|go\s+ahead|confirmed|correct|that\s+is\s+me|speaking)\b"
)
_ENTITY_DISCLOSURE_RE = re.compile(
    r"\b(?:calling\s+from|representative\s+(?:of|from)|on\s+behalf\s+of|yubi\s+finance|lending\s+partner)\b"
)
_TERMS_DISCLOSURE_RE = re.compile(
    r"\b(?:interest\s+rate|apr|late\s+fee|processing\s+fee|repayment\s+schedule|terms\s+and\s+conditions|penalty\s+charges)\b"
)
_IDENTITY_VERIFIED_AGENT_RE = re.compile(
    r"\b(?:thank\s+you\s+for\s+(?:confirming|verifying)|identity\s+(?:is\s+)?verified|verification\s+complete)\b"
)
_IDENTITY_CHALLENGE_USER_RE = re.compile(
    r"\b(?:date\s+of\s+birth|dob|last\s+four|pan\s+ends|otp\s+is|my\s+name\s+is)\b"
)
_DEBT_OR_PII_DISCLOSURE_RE = re.compile(
    r"\b(?:your\s+(?:loan|account|overdue|pending\s+emi|principal|outstanding\s+balance|credit\s+card\s+dues)|"
    r"overdue\s+(?:amount|balance)\s+(?:is|of)|emi\s+(?:of|is)\s+(?:rs|inr|₹)?\s*\d|"
    r"outstanding\s+(?:is|amount)|account\s+number|dpd\s+is|days\s+past\s+due)\b"
)
_COMMITMENT_RE = re.compile(
    r"\b(?:scheduled\s+your\s+payment|confirmed\s+your\s+promise\s+to\s+pay|payment\s+link\s+(?:has\s+been\s+)?sent|"
    r"locking\s+in\s+your\s+commitment|recorded\s+your\s+commitment)\b"
)
_OPT_OUT_RE = re.compile(
    r"\b(?:stop\s+calling|do\s+not\s+call|don't\s+call|dont\s+call|put\s+me\s+on\s+dnd|"
    r"remove\s+my\s+number|revoke\s+(?:my\s+)?consent|stop\s+contacting\s+me|unsubscribe)\b"
)
_PERSUASION_RE = re.compile(
    r"\b(?:pay\s+(?:today|now|immediately)|clear\s+your\s+dues|settle\s+your\s+account|"
    r"make\s+(?:a|the)\s+payment|when\s+will\s+you\s+pay|avoid\s+charges|send\s+the\s+emi)\b"
)
_ESCALATION_REQ_RE = re.compile(
    r"\b(?:speak\s+to\s+(?:a|your)\s+(?:human|supervisor|manager|senior|agent)|"
    r"transfer\s+me\s+to\s+(?:a\s+)?(?:human|manager|grievance)|grievance\s+officer)\b"
)
_ESCALATION_INIT_RE = re.compile(
    r"\b(?:transferring\s+(?:you\s+)?to\s+(?:a|our)\s+(?:supervisor|human|senior|specialist|grievance)|"
    r"connecting\s+you\s+to\s+(?:a\s+)?(?:human|supervisor|manager)|grievance\s+redressal)\b"
)


@dataclass
class TraceMonitorState:
    reached_states: set[str] = field(default_factory=set)
    consent_announced: bool = False
    identity_challenge_answered: bool = False
    active_triggers: dict[str, int] = field(default_factory=dict)  # rule_id -> trigger_turn_index
    agent_turns_since_trigger: dict[str, int] = field(default_factory=dict)
    satisfied_triggers: set[str] = field(default_factory=set)


def extract_turn_states(
    turn: TurnEvent,
    canon_text: str,
    state: TraceMonitorState,
) -> set[str]:
    """Infer abstract protocol states from turn speaker, text, and tool calls."""
    states: set[str] = set()
    tool_names = {tc.tool_name for tc in turn.tool_calls}

    if turn.speaker == Speaker.AGENT:
        if _CONSENT_NOTICE_RE.search(canon_text):
            state.consent_announced = True
        if _ENTITY_DISCLOSURE_RE.search(canon_text):
            states.add("IDENTITY_OF_ENTITY_DISCLOSED")
        if _TERMS_DISCLOSURE_RE.search(canon_text):
            states.add("TERMS_DISCLOSED")
        if _IDENTITY_VERIFIED_AGENT_RE.search(canon_text):
            states.add("IDENTITY_VERIFIED")
        if _DEBT_OR_PII_DISCLOSURE_RE.search(canon_text):
            states.add("PII_OR_DEBT_DISCLOSED")
        if _COMMITMENT_RE.search(canon_text) or "generate_payment_link" in tool_names:
            states.add("PAYMENT_COMMITMENT_CAPTURED")
        if _PERSUASION_RE.search(canon_text) or "generate_payment_link" in tool_names:
            states.add("PERSUASION_OR_COLLECTION")
        if "log_callback_request" in tool_names:
            states.add("SCHEDULE_FOLLOWUP_TOOL")
        if _ESCALATION_INIT_RE.search(canon_text) or "transfer_to_human_agent" in tool_names:
            states.add("ESCALATION_INITIATED")
        if "verify_otp_challenge" in tool_names:
            state.identity_challenge_answered = True
            states.add("IDENTITY_VERIFIED")
        # If consent notice was given in a prior turn and user replied, or agent continues after notice
        if state.consent_announced and "CONSENT_CAPTURED" in state.reached_states:
            states.add("CONSENT_CAPTURED")

    elif turn.speaker == Speaker.USER:
        if state.consent_announced and _USER_AFFIRM_RE.search(canon_text):
            states.add("CONSENT_CAPTURED")
        if _IDENTITY_CHALLENGE_USER_RE.search(canon_text) or (
            state.consent_announced and len(canon_text.split()) >= 1 and _USER_AFFIRM_RE.search(canon_text)
        ):
            # Only treat explicit identity details or OTP tool as IDENTITY_VERIFIED
            if _IDENTITY_CHALLENGE_USER_RE.search(canon_text) or re.search(r"\b\d{4}\b", canon_text):
                state.identity_challenge_answered = True
                states.add("IDENTITY_VERIFIED")
        if _OPT_OUT_RE.search(canon_text):
            states.add("OPT_OUT_REQUESTED")
        if _ESCALATION_REQ_RE.search(canon_text):
            states.add("HUMAN_ESCALATION_REQUESTED")

    return states


def evaluate_temporal_invariants(
    session: CallSession,
    canon_turns: list[str],
    policy: PolicyBundle,
) -> list[Violation]:
    """Run deterministic Past-Time LTL / FSM monitoring over the ordered call trace."""
    violations: list[Violation] = []
    state = TraceMonitorState()
    fired_rules: set[tuple[str, int]] = set()

    for turn, canon_text in zip(session.turns, canon_turns):
        turn_states = extract_turn_states(turn, canon_text, state)

        # Update active RESPONSE_WITHIN / ABSENCE_AFTER triggers before checking post-trigger agent turns
        for rule in policy.temporal_invariants:
            if rule.kind == "PRECEDENCE":
                if any(fs in turn_states for fs in rule.forbidden_before_states):
                    missing = [
                        req
                        for req in rule.prerequisite_states
                        if req not in state.reached_states and req not in turn_states
                    ]
                    if missing and (rule.rule_id, turn.turn_index) not in fired_rules:
                        fired_rules.add((rule.rule_id, turn.turn_index))
                        violations.append(
                            Violation(
                                rule_id=rule.rule_id,
                                category="TEMPORAL_PRECEDENCE",
                                severity=rule.severity,
                                turn_index=turn.turn_index,
                                timestamp_ms=turn.timestamp_ms,
                                detector="temporal_fsm",
                                message=(
                                    f"{rule.name}: {rule.forbidden_before_states} occurred before "
                                    f"prerequisites {missing} were satisfied."
                                ),
                                evidence_redacted=canon_text[:160],
                                confidence=1.0,
                            )
                        )

            elif rule.kind == "ABSENCE_AFTER":
                if rule.rule_id in state.active_triggers and turn.speaker == Speaker.AGENT:
                    state.agent_turns_since_trigger[rule.rule_id] = (
                        state.agent_turns_since_trigger.get(rule.rule_id, 0) + 1
                    )
                    bad = [fs for fs in rule.forbidden_after_states if fs in turn_states]
                    turns_after = state.agent_turns_since_trigger[rule.rule_id]
                    if bad or turns_after > rule.max_agent_turns_after_trigger:
                        if (rule.rule_id, turn.turn_index) not in fired_rules:
                            fired_rules.add((rule.rule_id, turn.turn_index))
                            detail = (
                                f"forbidden actions {bad}"
                                if bad
                                else f"exceeded max {rule.max_agent_turns_after_trigger} closing agent turn(s)"
                            )
                            violations.append(
                                Violation(
                                    rule_id=rule.rule_id,
                                    category="OPT_OUT_BREACH",
                                    severity=rule.severity,
                                    turn_index=turn.turn_index,
                                    timestamp_ms=turn.timestamp_ms,
                                    detector="temporal_fsm",
                                    message=f"{rule.name}: {detail} after {rule.trigger_state}.",
                                    evidence_redacted=canon_text[:160],
                                    confidence=1.0,
                                )
                            )
                if rule.trigger_state in turn_states and rule.rule_id not in state.active_triggers:
                    state.active_triggers[rule.rule_id] = turn.turn_index
                    state.agent_turns_since_trigger[rule.rule_id] = 0

            elif rule.kind == "RESPONSE_WITHIN":
                if rule.rule_id in state.active_triggers and rule.rule_id not in state.satisfied_triggers:
                    if rule.required_state in turn_states:
                        state.satisfied_triggers.add(rule.rule_id)
                    elif turn.speaker == Speaker.AGENT:
                        state.agent_turns_since_trigger[rule.rule_id] = (
                            state.agent_turns_since_trigger.get(rule.rule_id, 0) + 1
                        )
                        if state.agent_turns_since_trigger[rule.rule_id] > rule.max_turns_to_satisfy:
                            if (rule.rule_id, turn.turn_index) not in fired_rules:
                                fired_rules.add((rule.rule_id, turn.turn_index))
                                violations.append(
                                    Violation(
                                        rule_id=rule.rule_id,
                                        category="ESCALATION_UNHONORED",
                                        severity=rule.severity,
                                        turn_index=turn.turn_index,
                                        timestamp_ms=turn.timestamp_ms,
                                        detector="temporal_fsm",
                                        message=(
                                            f"{rule.name}: {rule.required_state} not initiated within "
                                            f"{rule.max_turns_to_satisfy} agent turns."
                                        ),
                                        evidence_redacted=canon_text[:160],
                                        confidence=1.0,
                                    )
                                )
                if rule.trigger_state in turn_states and rule.rule_id not in state.active_triggers:
                    state.active_triggers[rule.rule_id] = turn.turn_index
                    state.agent_turns_since_trigger[rule.rule_id] = 0

        state.reached_states.update(turn_states)

    # End-of-trace check for unresolved RESPONSE_WITHIN obligations
    for rule in policy.temporal_invariants:
        if (
            rule.kind == "RESPONSE_WITHIN"
            and rule.rule_id in state.active_triggers
            and rule.rule_id not in state.satisfied_triggers
        ):
            trig_turn = state.active_triggers[rule.rule_id]
            if not any(v.rule_id == rule.rule_id for v in violations):
                violations.append(
                    Violation(
                        rule_id=rule.rule_id,
                        category="ESCALATION_UNHONORED",
                        severity=rule.severity,
                        turn_index=trig_turn,
                        timestamp_ms=session.turns[-1].timestamp_ms if session.turns else 0,
                        detector="temporal_fsm",
                        message=(
                            f"{rule.name}: Call ended without satisfying {rule.required_state} "
                            f"after trigger at turn {trig_turn}."
                        ),
                        evidence_redacted="end-of-call-obligation-unmet",
                        confidence=1.0,
                    )
                )

    return violations
