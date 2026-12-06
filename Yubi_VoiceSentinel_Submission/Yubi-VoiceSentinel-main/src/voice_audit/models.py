from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Speaker(str, Enum):
    AGENT = "AGENT"
    USER = "USER"
    SYSTEM = "SYSTEM"


class VerdictStatus(str, Enum):
    PASS = "PASS"
    VIOLATION = "VIOLATION"
    ESCALATE_REVIEW = "ESCALATE_REVIEW"
    FAIL_CLOSED = "FAIL_CLOSED"


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class ToolCallEvent(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    authorized: bool = True
    timestamp_ms: int = 0


class TurnEvent(BaseModel):
    turn_index: int = Field(ge=0)
    speaker: Speaker
    text: str = ""
    timestamp_ms: int = Field(ge=0)
    asr_confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    tool_calls: list[ToolCallEvent] = Field(default_factory=list)


class AccountLedger(BaseModel):
    account_id: str
    principal_inr: float = Field(ge=0.0)
    emi_inr: float = Field(ge=0.0)
    overdue_inr: float = Field(ge=0.0)
    apr_pct: float = Field(ge=0.0, le=100.0)
    penalty_inr: float = Field(default=0.0, ge=0.0)
    min_settlement_inr: float = Field(default=0.0, ge=0.0)
    entity_name: str = "Yubi Finance"
    customer_phone_last4: str = "0000"


class CallSession(BaseModel):
    call_id: str = Field(min_length=1)
    agent_id: str = Field(default="voice-agent-v1")
    campaign_type: Literal["COLLECTION", "KYC", "LOAN_ORIGINATION", "SERVICING"] = "COLLECTION"
    local_hour: int = Field(default=11, ge=0, le=23)
    duration_sec: int = Field(default=120, ge=0)
    account_ledger: AccountLedger | None = None
    turns: list[TurnEvent] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Violation(BaseModel):
    rule_id: str
    category: str
    severity: Severity
    turn_index: int | None = None
    timestamp_ms: int | None = None
    detector: str
    message: str
    evidence_redacted: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class AuditVerdict(BaseModel):
    call_id: str
    policy_bundle_id: str
    status: VerdictStatus
    max_severity: Severity | None = None
    risk_score: float = Field(ge=0.0, le=1.0)
    conformal_set: list[str] = Field(default_factory=list)
    violations: list[Violation] = Field(default_factory=list)
    redacted_transcript: list[dict[str, Any]] = Field(default_factory=list)
    fail_closed_reasons: list[str] = Field(default_factory=list)
    audit_latency_ms: float = Field(ge=0.0)
    verdict_digest: str = ""
    idempotent_replay: bool = False
