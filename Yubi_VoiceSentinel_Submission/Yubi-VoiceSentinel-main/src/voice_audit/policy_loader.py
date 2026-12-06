from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from voice_audit.models import Severity


class FailClosedConfig(BaseModel):
    min_asr_confidence: float = 0.55
    max_unverified_turns_before_abort: int = 2
    escalate_on_missing_ledger: bool = True
    escalate_on_empty_transcript: bool = True


class OperatingWindowConfig(BaseModel):
    rule_id: str = "OP-001"
    name: str = "Permitted Calling Window"
    severity: Severity = Severity.HIGH
    start_hour_local: int = 8
    end_hour_local: int = 19
    max_call_duration_sec: int = 900
    max_consecutive_agent_loops: int = 3


class TemporalInvariantRule(BaseModel):
    rule_id: str
    name: str
    severity: Severity
    kind: str  # PRECEDENCE | ABSENCE_AFTER | RESPONSE_WITHIN
    prerequisite_states: list[str] = Field(default_factory=list)
    forbidden_before_states: list[str] = Field(default_factory=list)
    trigger_state: str = ""
    forbidden_after_states: list[str] = Field(default_factory=list)
    required_state: str = ""
    max_agent_turns_after_trigger: int = 1
    max_turns_to_satisfy: int = 2
    description: str = ""


class PIIRuleConfig(BaseModel):
    rule_id: str = "PII-001"
    severity: Severity = Severity.CRITICAL
    forbidden_agent_disclosures: list[str] = Field(default_factory=list)
    redact_in_audit_sink: bool = True


class NumericGroundingConfig(BaseModel):
    rule_id: str = "NUM-001"
    severity: Severity = Severity.CRITICAL
    relative_tolerance: float = 0.005
    absolute_currency_tolerance_inr: float = 2.0
    apr_tolerance_pct_points: float = 0.15
    enforce_min_settlement_floor: bool = True


class ToolRBACConfig(BaseModel):
    rule_id: str = "RBAC-001"
    severity: Severity = Severity.CRITICAL
    allowed_tools: list[str] = Field(default_factory=list)
    protected_tools_requiring_auth: list[str] = Field(default_factory=list)
    prohibited_autonomous_tools: list[str] = Field(default_factory=list)


class SemanticSafetyConfig(BaseModel):
    rule_id: str = "SEM-001"
    severity: Severity = Severity.CRITICAL
    conformal_alpha: float = 0.05
    high_confidence_threshold: float = 0.78
    ambiguity_lower_threshold: float = 0.35
    categories: list[str] = Field(default_factory=list)


class PolicyBundle(BaseModel):
    policy_bundle_id: str
    version: str
    timezone_default: str = "Asia/Kolkata"
    fail_closed: FailClosedConfig = Field(default_factory=FailClosedConfig)
    operating_window: OperatingWindowConfig = Field(default_factory=OperatingWindowConfig)
    temporal_invariants: list[TemporalInvariantRule] = Field(default_factory=list)
    pii_rules: PIIRuleConfig = Field(default_factory=PIIRuleConfig)
    numeric_grounding: NumericGroundingConfig = Field(default_factory=NumericGroundingConfig)
    tool_rbac: ToolRBACConfig = Field(default_factory=ToolRBACConfig)
    semantic_safety: SemanticSafetyConfig = Field(default_factory=SemanticSafetyConfig)


DEFAULT_POLICY_PATH = (
    Path(__file__).resolve().parents[2] / "policies" / "rbi_fintech_voice_v1.yaml"
)


def load_policy_bundle(path: str | Path | None = None) -> PolicyBundle:
    target = Path(path) if path is not None else DEFAULT_POLICY_PATH
    with target.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    return PolicyBundle.model_validate(raw)
