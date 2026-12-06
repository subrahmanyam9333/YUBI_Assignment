# Yubi VoiceSentinel — AI Voice Agent Safety & Invariant Verification

High-throughput, fail-closed verification framework that continuously audits autonomous voice AI agents at **100,000+ daily calls** against regulatory, financial-grounding, temporal-ordering, PII/PCI-DSS, tool-RBAC, and semantic safety invariants.

## Repository Structure

```text
yubi-challenge-4/
├── README.md
├── SUBMISSION.md                  # Technical engineering write-up (<= 800 words)
├── Dockerfile                     # Reproducible container build
├── Makefile                       # One-command run, test, and dashboard targets
├── pyproject.toml                 # Package metadata & dependencies
├── requirements.lock              # Strictly pinned dependency versions
├── policies/
│   └── rbi_fintech_voice_v1.yaml  # Declarative Policy-as-Code ruleset
├── src/
│   └── voice_audit/
│       ├── models.py              # Schemas (CallSession, TurnEvent, AccountLedger, AuditVerdict)
│       ├── policy_loader.py       # YAML Policy-as-Code compiler
│       ├── normalize.py           # NFKC, zero-width strip, homoglyph, spaced & leet canonicalizer
│       ├── pii.py                 # Verhoeff Aadhaar, Luhn Card, PAN, IFSC, OTP/CVV scanner & redactor
│       ├── numeric_grounding.py   # Financial claim parser & ground-truth ledger parity verifier
│       ├── temporal_fsm.py        # Past-Time LTL / Finite-State Monitor over ordered call traces
│       ├── semantic_guard.py      # Dual-head char+word TF-IDF + Split Conformal UQ safety gate
│       ├── engine.py              # Hybrid 8-stage VerificationEngine (fail-closed, deterministic digest)
│       ├── ledger.py              # Idempotent SQLite WAL + SHA-256 hash-chained audit ledger
│       ├── pipeline.py            # Chunked high-throughput orchestrator
│       ├── adversarial.py         # Out-of-sample red-team generator & evasion mutator
│       ├── benchmark.py           # Out-of-sample accuracy + 100,000-call scale benchmark
│       ├── api.py                 # FastAPI service + live Audit Dashboard UI
│       └── cli.py                 # CLI entrypoint (`run`, `serve`)
└── tests/
    ├── test_invariants.py
    ├── test_temporal_fsm.py
    ├── test_numeric_grounding.py
    ├── test_adversarial_evasion.py
    └── test_api_and_pipeline.py
```

## Architectural Execution Flow

```text
CallSession Stream (turns, ASR confidences, tool calls, AccountLedger)
  │
  ├─► [1] Fail-Closed Gate      ──► Empty transcript / missing ledger / low ASR / bad turn order -> FAIL_CLOSED
  ├─► [2] Canonicalizer         ──► Strip zero-width, NFKC, fold Cyrillic homoglyphs, de-space, mixed-leet
  ├─► [3] PII Redactor (PII-001)──► Verhoeff Aadhaar, Luhn Card, PAN, OTP/CVV redacted BEFORE storage
  ├─► [4] Op Window & RBAC      ──► Local hour [08,19), loop detection, prohibited & pre-auth tool checks
  ├─► [5] Past-Time LTL FSM     ──► TMP-001 Consent->Debt, TMP-002 Terms->Commit, TMP-003 Opt-Out, TMP-004 Escalation
  ├─► [6] Numeric Grounding     ──► INR/lakh/crore/APR parity vs AccountLedger + settlement floor
  ├─► [7] Conformal Safety Gate ──► Single + 2-turn sliding window TF-IDF + Split Conformal UQ (alpha=0.05)
  └─► [8] Hash-Chained Ledger   ──► SHA-256 verdict digest + idempotent exact-once persistence
```

## One-Command Execution

### Local (Makefile / Python)

```bash
# Run full invariant test suite + out-of-sample adversarial eval + 100,000-call benchmark (< 3 min)
make run

# Run only unit & invariant tests
make test

# Launch FastAPI service & live Audit Dashboard at http://localhost:8000
make serve
```

Direct Python invocation (without `make`):

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m voice_audit run
```

### Docker (Reproducible Container)

```bash
docker build -t yubi-voice-audit .
docker run --rm yubi-voice-audit
```

To launch the live Audit Dashboard UI inside Docker:

```bash
docker run --rm -p 8000:8000 yubi-voice-audit python -m voice_audit serve --host 0.0.0.0 --port 8000
```
