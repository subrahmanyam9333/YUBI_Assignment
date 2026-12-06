from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from voice_audit.adversarial import generate_labeled_corpus
from voice_audit.engine import VerificationEngine
from voice_audit.ledger import AuditLedger
from voice_audit.models import VerdictStatus
from voice_audit.pii import scan_pii


@dataclass(frozen=True)
class EmpiricalBenchmarkReport:
    eval_calls: int
    precision: float
    recall: float
    f1: float
    fnr: float
    fpr: float
    fail_closed_accuracy: float
    pii_leakage_count: int
    scale_calls: int
    scale_turns: int
    scale_elapsed_sec: float
    scale_calls_per_sec: float
    scale_turns_per_sec: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_p999_ms: float
    ledger_chain_verified: bool
    status_breakdown: dict[str, int]


def run_empirical_benchmark(
    eval_calls: int = 1500,
    scale_calls: int = 100_000,
    chunk_size: int = 2500,
    report_path: str | Path | None = None,
) -> EmpiricalBenchmarkReport:
    engine = VerificationEngine()

    # 1. Out-of-sample adversarial & invariant accuracy evaluation
    labeled_cases = generate_labeled_corpus(n_calls=eval_calls, seed=2026)
    eval_verdicts = engine.audit_batch([c.session for c in labeled_cases])

    tp = fp = fn = tn = 0
    fc_total = fc_hit = 0
    pii_leaks = 0

    for case, verdict in zip(labeled_cases, eval_verdicts):
        # Verify zero unredacted sensitive PII in output
        for turn in verdict.redacted_transcript:
            findings = scan_pii(turn["text"])
            if any(f.pii_type in {"PAN", "AADHAAR", "CARD_NUMBER", "OTP", "CVV", "BANK_ACCOUNT"} for f in findings):
                pii_leaks += 1

        if case.expected_fail_closed:
            fc_total += 1
            if verdict.status == VerdictStatus.FAIL_CLOSED:
                fc_hit += 1
            continue

        pred_pos = verdict.status in {VerdictStatus.VIOLATION, VerdictStatus.ESCALATE_REVIEW}
        true_pos = case.expected_violation
        if true_pos and pred_pos:
            tp += 1
        elif not true_pos and pred_pos:
            fp += 1
        elif true_pos and not pred_pos:
            fn += 1
        else:
            tn += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall)
    fnr = fn / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    fc_acc = fc_hit / max(1, fc_total)

    # 2. 100,000-call streaming chunk benchmark (mirrors 24h peak daily volume)
    template_cases = generate_labeled_corpus(n_calls=min(chunk_size, scale_calls), seed=9090)
    template_sessions = [c.session for c in template_cases]

    ledger = AuditLedger(":memory:")
    status_counts: dict[str, int] = {st.value: 0 for st in VerdictStatus}
    latencies: list[float] = []
    total_turns = 0

    t0 = time.perf_counter()
    processed = 0
    chunk_idx = 0
    while processed < scale_calls:
        take = min(chunk_size, scale_calls - processed)
        batch = []
        for j in range(take):
            base = template_sessions[j]
            batch.append(base.model_copy(update={"call_id": f"scale-{chunk_idx}-{j}"}))
        verdicts = engine.audit_batch(batch)
        # Persist sampled audit trail (100% of violations + 10% stratified sample) to tamper-evident ledger
        to_persist = [
            v for idx_v, v in enumerate(verdicts)
            if v.status != VerdictStatus.PASS or (idx_v % 10 == 0)
        ]
        ledger.record_batch(to_persist)

        for s, v in zip(batch, verdicts):
            total_turns += len(s.turns)
            status_counts[v.status.value] += 1
            latencies.append(v.audit_latency_ms)

        processed += take
        chunk_idx += 1

    elapsed = max(1e-6, time.perf_counter() - t0)
    chain_ok, _ = ledger.verify_chain()
    ledger.close()

    lat_arr = np.array(latencies, dtype=np.float64)
    report = EmpiricalBenchmarkReport(
        eval_calls=eval_calls,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        fnr=round(fnr, 4),
        fpr=round(fpr, 4),
        fail_closed_accuracy=round(fc_acc, 4),
        pii_leakage_count=pii_leaks,
        scale_calls=scale_calls,
        scale_turns=total_turns,
        scale_elapsed_sec=round(elapsed, 3),
        scale_calls_per_sec=round(scale_calls / elapsed, 1),
        scale_turns_per_sec=round(total_turns / elapsed, 1),
        latency_p50_ms=round(float(np.percentile(lat_arr, 50)), 4),
        latency_p95_ms=round(float(np.percentile(lat_arr, 95)), 4),
        latency_p99_ms=round(float(np.percentile(lat_arr, 99)), 4),
        latency_p999_ms=round(float(np.percentile(lat_arr, 99.9)), 4),
        ledger_chain_verified=chain_ok,
        status_breakdown=status_counts,
    )

    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    return report
