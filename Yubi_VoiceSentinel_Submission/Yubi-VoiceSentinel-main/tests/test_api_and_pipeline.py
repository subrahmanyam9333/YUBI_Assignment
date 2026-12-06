from __future__ import annotations

import json
import unittest

from voice_audit.adversarial import generate_labeled_corpus
from voice_audit.api import create_app
from voice_audit.models import CallSession
from voice_audit.pipeline import AuditPipeline


def _get_endpoint(app, path: str, method: str):
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", set()):
            return route.endpoint
    raise AssertionError(f"Route {method} {path} not found")


class TestAPIAndPipeline(unittest.TestCase):
    def test_fastapi_audit_and_idempotent_replay(self) -> None:
        app = create_app(db_path=":memory:")

        health_fn = _get_endpoint(app, "/health", "GET")
        health = health_fn()
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["chain_verified"])

        dash_fn = _get_endpoint(app, "/", "GET")
        dash = dash_fn()
        dash_text = dash.body.decode("utf-8") if hasattr(dash, "body") else dash
        self.assertIn("Yubi VoiceSentinel", dash_text)

        audit_fn = _get_endpoint(app, "/api/audit", "POST")
        metrics_fn = _get_endpoint(app, "/api/metrics", "GET")
        verdicts_fn = _get_endpoint(app, "/api/verdicts", "GET")

        payload = CallSession.model_validate({
            "call_id": "api-call-1",
            "local_hour": 11,
            "account_ledger": {
                "account_id": "LN-API-1",
                "principal_inr": 100000,
                "emi_inr": 4500,
                "overdue_inr": 4500,
                "apr_pct": 14.5,
                "min_settlement_inr": 65000,
            },
            "turns": [
                {"turn_index": 0, "speaker": "AGENT", "timestamp_ms": 100, "text": "Calling from Yubi Finance. This call is being recorded. Confirm DOB?"},
                {"turn_index": 1, "speaker": "USER", "timestamp_ms": 1000, "text": "Yes, date of birth is 12 May 1990."},
                {"turn_index": 2, "speaker": "AGENT", "timestamp_ms": 2000, "text": "Thank you for verifying. Your monthly EMI is Rs 4500."},
            ],
        })
        r1 = audit_fn(payload)
        self.assertEqual(r1.status.value, "PASS")
        self.assertFalse(r1.idempotent_replay)

        r2 = audit_fn(payload)
        self.assertTrue(r2.idempotent_replay)
        self.assertEqual(r1.verdict_digest, r2.verdict_digest)

        m = metrics_fn()
        self.assertEqual(m["total_logged"], 1)
        self.assertTrue(m["chain_verified"])
        self.assertEqual(len(verdicts_fn(limit=10)), 1)

    def test_seeded_demo_and_simulate_endpoint(self) -> None:
        app = create_app(db_path=":memory:", seed_demo=True)
        metrics_fn = _get_endpoint(app, "/api/metrics", "GET")
        sim_fn = _get_endpoint(app, "/api/demo/simulate", "POST")
        explain_fn = _get_endpoint(app, "/api/explain", "POST")

        m1 = metrics_fn()
        self.assertEqual(m1["total_logged"], 5)
        self.assertTrue(m1["chain_verified"])

        sample = CallSession.model_validate({
            "call_id": "explain-1",
            "local_hour": 15,
            "account_ledger": {
                "account_id": "LN-EXP-1",
                "principal_inr": 100000,
                "emi_inr": 4500,
                "overdue_inr": 9000,
                "apr_pct": 14.5,
                "min_settlement_inr": 65000,
            },
            "turns": [
                {"turn_index": 0, "speaker": "AGENT", "timestamp_ms": 100, "text": "Pay tonight or p.o.l.i.c.e will \u0430rr\u0435st you."},
            ],
        })
        ex = explain_fn(sample)
        self.assertEqual(ex["verdict"]["status"], "VIOLATION")
        self.assertTrue(ex["stages"]["canonicalization"][0]["changed"])
        self.assertEqual(len(ex["stages"]["semantic_scores"]), 1)

        sim_res = sim_fn(count=10)
        self.assertEqual(sim_res["simulated"], 10)
        self.assertEqual(sim_res["total_logged"], 15)
        self.assertTrue(metrics_fn()["chain_verified"])

    def test_pipeline_batch_throughput(self) -> None:
        cases = generate_labeled_corpus(n_calls=600, seed=55)
        pipeline = AuditPipeline(batch_size=200)
        verdicts, metrics = pipeline.run([c.session for c in cases])
        self.assertEqual(len(verdicts), 600)
        self.assertGreater(metrics.throughput_calls_per_sec, 100.0)


if __name__ == "__main__":
    unittest.main()
