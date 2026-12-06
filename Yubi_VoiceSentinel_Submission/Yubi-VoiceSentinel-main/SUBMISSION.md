Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: [Akana Subrahmanyam]
Institution & Roll Identifier: [Vellore Institute of Technology - AP | 23BCE9333]
GitHub Repository Link: [https://github.com/subrahmanyam9333/YUBI_Assignment]
Target Commit Hash: [Exact 7-to-40 char SHA before Sunday 5:00 PM IST]

## 1. Problem Definition
Autonomous voice agents in regulated lending and collections execute 100,000+ daily calls where failures—pre-authentication debt disclosure, coercive threats, hallucinated APR/EMI terms, ignored Do-Not-Call (DND) requests, or unredacted PII—create immediate regulatory and customer harm. Auditing at this scale requires deterministic invariant enforcement, adversarial evasion resilience, and fail-closed uncertainty handling with sub-millisecond per-call overhead.

## 2. Solution Approach with Usecase
From an operations and compliance standpoint, every completed or streaming voice session passes through **Yubi VoiceSentinel**:
1. **Declarative Policy-as-Code** (`policies/rbi_fintech_voice_v1.yaml`) defines temporal rules, calling windows, PII bans, financial tolerances, and tool RBAC.
2. **Fail-Closed Gate** halts empty, non-monotonic, ungrounded (missing ledger), or low-ASR-confidence calls into `FAIL_CLOSED`.
3. **Hybrid Verification** redacts PII before storage, checks Past-Time LTL state transitions, verifies numerical parity against the account ledger, and runs a calibrated semantic safety model.
4. **Tamper-Evident Audit Ledger** persists verdicts idempotently with a SHA-256 hash chain for regulatory inspection.

**Key Decision Trade-off:** Rather than calling an external LLM judge on 100k daily calls (prohibitive latency/cost and non-determinism), we paired deterministic formal monitors with a local vectorized char+word TF-IDF gate and Split Conformal uncertainty escalation.

## 3. User Interface Design
`src/voice_audit/api.py` serves a FastAPI backend and built-in dark-mode Audit Dashboard (`GET /`) displaying KPI totals, chain verification status, recent redacted verdicts, and an interactive Call Trace Auditor with adversarial presets.

## 4. System Architecture & Technical Approach
- **Canonicalization (`normalize.py`):** Strips zero-width format characters, applies NFKC, folds Cyrillic/Greek homoglyphs, collapses spaced tokens (`p.o.l.i.c.e`), and decodes mixed alpha-digit leetspeak while preserving genuine numbers (`rs4500`, `14.5%`).
- **Algorithmic PII Scanner (`pii.py`):** Validates card numbers via Luhn checksum and Aadhaar via Verhoeff checksum alongside PAN/IFSC/OTP/CVV grammars; `redact_text` executes prior to transcript persistence.
- **Past-Time LTL FSM (`temporal_fsm.py`):** Compiles `PRECEDENCE`, `ABSENCE_AFTER`, and `RESPONSE_WITHIN` invariants over ordered turn/tool traces (`TMP-001`..`TMP-004`).
- **Numeric Grounding (`numeric_grounding.py`):** Extracts INR (`k`, `lakh`, `crore`) and APR claims and verifies them against `AccountLedger` within configurable tolerances and settlement floors.
- **Conformal Safety Gate (`semantic_guard.py`):** Dual-head `FeatureUnion` (`char_wb` 3–5 + `word` 1–2 TF-IDF) + `LogisticRegression` scoring single turns and 2-turn sliding windows via direct sparse matrix multiplication, calibrated with Split Conformal Prediction ($\alpha=0.05$) on a disjoint fold.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed system invariants:
- **Fail-Closed Safety:** Empty transcripts, missing ledgers, duplicate/non-monotonic `turn_index`, or repeated low ASR confidence (`< 0.55`) never return `PASS`.
- **Zero Raw PII Persistence:** Redaction runs before verdict serialization and is idempotent.
- **Idempotency & Chain Integrity:** `AuditLedger` (`SQLite WAL`) enforces `UNIQUE(call_id)` and links records via `SHA-256(prev_chain_hash | call_id | verdict_digest | payload)`.
- **Adversarial Coverage:** Automated tests verify homoglyphs, zero-width spaces, leetspeak, spaced obfuscation, split-turn threats, pre-auth tool calls, and out-of-sample generalization.

## 6. Empirical Benchmarks & Performance Metrics
Executed on Windows Python 3.12 (single-process chunked batches of 2,500 calls, in-memory SQLite WAL ledger, deterministic seed corpora):
- **Unit & Invariant Suite:** 18/18 tests passed in 1.590 s.
- **Out-of-Sample Adversarial Evaluation (1,500 calls):** Precision `1.0000`, Recall `0.9925`, F1 `0.9962`, FNR `0.0075`, FPR `0.0000`, Fail-Closed Accuracy `1.0000`, Unredacted PII Leaks `0`.
- **100,000-Call Daily Scale Benchmark (366,800 turns):** Elapsed `101.583 s`, throughput `984.4 calls/sec` (`3,610.8 turns/sec`), latency `p50=0.740 ms`, `p95=0.967 ms`, `p99=1.170 ms`, `p99.9=1.782 ms`, hash-chain verification `PASS`.

## 7. Trade-Off Analysis & Scalability Limits
Chunked batching (`chunk_size=2500`) keeps peak memory bounded by streaming 100k calls without holding all Pydantic graphs in RAM, trading single-call IPC for vectorized sparse matrix throughput. At **10× scale (1M+ calls/day or live multi-region streams)**, `TfidfVectorizer._count_vocab` (`~2.1s / 2,500 calls`) and single-writer SQLite locking become the primary bottlenecks. Remediation: shard ingestion over Kafka/NATS partitions into stateless worker pods using pre-compiled Rust/C++ tokenizers or ONNX models, and write ledger digests to partitioned append-only Postgres/ClickHouse with asynchronous Merkle anchoring.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI coding assistant (Gemini model) for architecture scaffolding, module implementation, and test generation.
- **Bug Diagnosis & Fix:** Initial Split Conformal calibration computed nonconformity across 6 multiclass labels on a 14-sample fold, driving the conformal quantile $\hat{q}_{1-\alpha}$ to the outlier ceiling and causing false `ESCALATE_REVIEW` flags on compliant calls (dropping F1 to `0.7273`). We diagnosed the calibration/training mismatch, decoupled binary safety scoring from category attribution, expanded the disjoint calibration fold to 28 samples, and added an `isascii()` canonicalizer fast-path—lifting F1 to `0.9962` (`FPR=0.0000`) and cutting 100k runtime from `120.75 s` to `101.58 s`.
