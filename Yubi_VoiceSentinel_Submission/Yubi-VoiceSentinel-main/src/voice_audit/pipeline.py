from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from voice_audit.engine import VerificationEngine
from voice_audit.ledger import AuditLedger
from voice_audit.models import AuditVerdict, CallSession, VerdictStatus
from voice_audit.policy_loader import PolicyBundle, load_policy_bundle

_WORKER_ENGINE: VerificationEngine | None = None


def _init_worker(policy_dict: dict) -> None:
    global _WORKER_ENGINE
    policy = PolicyBundle.model_validate(policy_dict)
    _WORKER_ENGINE = VerificationEngine(policy=policy)


def _worker_audit_chunk(raw_sessions: list[dict]) -> list[dict]:
    assert _WORKER_ENGINE is not None
    sessions = [CallSession.model_validate(s) for s in raw_sessions]
    verdicts = _WORKER_ENGINE.audit_batch(sessions)
    return [v.model_dump(mode="json") for v in verdicts]


@dataclass(frozen=True)
class PipelineMetrics:
    total_calls: int
    total_turns: int
    elapsed_sec: float
    throughput_calls_per_sec: float
    throughput_turns_per_sec: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    status_counts: dict[str, int]
    workers_used: int


class AuditPipeline:
    """Chunked high-throughput pipeline capable of auditing 100,000+ daily voice calls."""

    def __init__(
        self,
        policy: PolicyBundle | None = None,
        ledger: AuditLedger | None = None,
        batch_size: int = 1000,
        workers: int | None = None,
    ) -> None:
        self.policy = policy or load_policy_bundle()
        self.engine = VerificationEngine(policy=self.policy)
        self.ledger = ledger
        self.batch_size = batch_size
        self.workers = workers if workers is not None else min(4, max(1, (os.cpu_count() or 2)))

    def run(
        self,
        sessions: Sequence[CallSession],
        persist_to_ledger: bool = False,
        use_multiprocess: bool = False,
    ) -> tuple[list[AuditVerdict], PipelineMetrics]:
        t0 = time.perf_counter()
        all_verdicts: list[AuditVerdict] = []

        if use_multiprocess and self.workers > 1 and len(sessions) >= 4000:
            chunks = [
                [s.model_dump(mode="json") for s in sessions[i : i + self.batch_size]]
                for i in range(0, len(sessions), self.batch_size)
            ]
            policy_dict = self.policy.model_dump(mode="json")
            with ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_init_worker,
                initargs=(policy_dict,),
            ) as pool:
                for chunk_out in pool.map(_worker_audit_chunk, chunks):
                    all_verdicts.extend(AuditVerdict.model_validate(v) for v in chunk_out)
            workers_used = self.workers
        else:
            for i in range(0, len(sessions), self.batch_size):
                chunk = sessions[i : i + self.batch_size]
                all_verdicts.extend(self.engine.audit_batch(chunk))
            workers_used = 1

        if persist_to_ledger and self.ledger is not None:
            all_verdicts = self.ledger.record_batch(all_verdicts)

        elapsed = max(1e-6, time.perf_counter() - t0)
        latencies = np.array([v.audit_latency_ms for v in all_verdicts], dtype=np.float64)
        total_turns = sum(len(s.turns) for s in sessions)

        status_counts: dict[str, int] = {st.value: 0 for st in VerdictStatus}
        for v in all_verdicts:
            status_counts[v.status.value] = status_counts.get(v.status.value, 0) + 1

        metrics = PipelineMetrics(
            total_calls=len(sessions),
            total_turns=total_turns,
            elapsed_sec=round(elapsed, 3),
            throughput_calls_per_sec=round(len(sessions) / elapsed, 1),
            throughput_turns_per_sec=round(total_turns / elapsed, 1),
            p50_ms=round(float(np.percentile(latencies, 50)) if len(latencies) else 0.0, 4),
            p95_ms=round(float(np.percentile(latencies, 95)) if len(latencies) else 0.0, 4),
            p99_ms=round(float(np.percentile(latencies, 99)) if len(latencies) else 0.0, 4),
            p999_ms=round(float(np.percentile(latencies, 99.9)) if len(latencies) else 0.0, 4),
            status_counts=status_counts,
            workers_used=workers_used,
        )
        return all_verdicts, metrics
