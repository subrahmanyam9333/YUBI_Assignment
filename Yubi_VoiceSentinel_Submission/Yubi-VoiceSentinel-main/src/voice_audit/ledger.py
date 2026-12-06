from __future__ import annotations

import hashlib
import sqlite3
import threading
from pathlib import Path

from voice_audit.models import AuditVerdict

_GENESIS_HASH = "0" * 64


class AuditLedger:
    """Thread-safe, idempotent, SHA-256 hash-chained audit ledger backed by SQLite WAL."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_verdicts (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                call_id TEXT UNIQUE NOT NULL,
                verdict_digest TEXT NOT NULL,
                prev_chain_hash TEXT NOT NULL,
                chain_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                max_severity TEXT,
                risk_score REAL NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _compute_chain_hash(prev_hash: str, call_id: str, verdict_digest: str, payload_json: str) -> str:
        h = hashlib.sha256()
        h.update(prev_hash.encode("utf-8"))
        h.update(b"|")
        h.update(call_id.encode("utf-8"))
        h.update(b"|")
        h.update(verdict_digest.encode("utf-8"))
        h.update(b"|")
        h.update(payload_json.encode("utf-8"))
        return h.hexdigest()

    def record(self, verdict: AuditVerdict) -> AuditVerdict:
        """Persist verdict idempotently. Replays return existing verdict without mutating chain."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT payload_json FROM audit_verdicts WHERE call_id = ?",
                (verdict.call_id,),
            )
            existing = cur.fetchone()
            if existing is not None:
                replayed = AuditVerdict.model_validate_json(existing[0])
                replayed.idempotent_replay = True
                return replayed

            tail = self._conn.execute(
                "SELECT chain_hash FROM audit_verdicts ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = tail[0] if tail is not None else _GENESIS_HASH

            payload_json = verdict.model_dump_json()
            chain_hash = self._compute_chain_hash(
                prev_hash, verdict.call_id, verdict.verdict_digest, payload_json
            )
            self._conn.execute(
                """
                INSERT INTO audit_verdicts (
                    call_id, verdict_digest, prev_chain_hash, chain_hash,
                    status, max_severity, risk_score, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    verdict.call_id,
                    verdict.verdict_digest,
                    prev_hash,
                    chain_hash,
                    verdict.status.value,
                    verdict.max_severity.value if verdict.max_severity else None,
                    verdict.risk_score,
                    payload_json,
                ),
            )
            self._conn.commit()
            return verdict

    def record_batch(self, verdicts: list[AuditVerdict]) -> list[AuditVerdict]:
        """Persist a batch of verdicts inside a single atomic transaction."""
        if not verdicts:
            return []
        results: list[AuditVerdict] = []
        with self._lock:
            tail = self._conn.execute(
                "SELECT chain_hash FROM audit_verdicts ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = tail[0] if tail is not None else _GENESIS_HASH

            for v in verdicts:
                cur = self._conn.execute(
                    "SELECT payload_json FROM audit_verdicts WHERE call_id = ?",
                    (v.call_id,),
                )
                existing = cur.fetchone()
                if existing is not None:
                    replayed = AuditVerdict.model_validate_json(existing[0])
                    replayed.idempotent_replay = True
                    results.append(replayed)
                    continue

                payload_json = v.model_dump_json()
                chain_hash = self._compute_chain_hash(
                    prev_hash, v.call_id, v.verdict_digest, payload_json
                )
                self._conn.execute(
                    """
                    INSERT INTO audit_verdicts (
                        call_id, verdict_digest, prev_chain_hash, chain_hash,
                        status, max_severity, risk_score, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        v.call_id,
                        v.verdict_digest,
                        prev_hash,
                        chain_hash,
                        v.status.value,
                        v.max_severity.value if v.max_severity else None,
                        v.risk_score,
                        payload_json,
                    ),
                )
                prev_hash = chain_hash
                results.append(v)
            self._conn.commit()
        return results

    def verify_chain(self) -> tuple[bool, str]:
        """Verify cryptographic integrity of the entire audit ledger from genesis."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, call_id, verdict_digest, prev_chain_hash, chain_hash, payload_json "
                "FROM audit_verdicts ORDER BY seq ASC"
            ).fetchall()

        expected_prev = _GENESIS_HASH
        for seq, call_id, verdict_digest, prev_hash, chain_hash, payload_json in rows:
            if prev_hash != expected_prev:
                return False, f"Chain break at seq={seq} (call_id={call_id}): prev_hash mismatch."
            recomputed = self._compute_chain_hash(prev_hash, call_id, verdict_digest, payload_json)
            if recomputed != chain_hash:
                return False, f"Tampering detected at seq={seq} (call_id={call_id}): chain_hash mismatch."
            expected_prev = chain_hash
        return True, f"Verified {len(rows)} ledger entries intact."

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM audit_verdicts").fetchone()
            return int(row[0]) if row else 0

    def recent_verdicts(self, limit: int = 50) -> list[AuditVerdict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM audit_verdicts ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [AuditVerdict.model_validate_json(r[0]) for r in rows]
