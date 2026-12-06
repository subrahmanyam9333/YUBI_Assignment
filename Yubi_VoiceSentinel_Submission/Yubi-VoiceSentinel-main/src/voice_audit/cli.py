from __future__ import annotations

import argparse
import sys

import uvicorn
from rich.console import Console
from rich.table import Table

from voice_audit.benchmark import run_empirical_benchmark


def _cmd_run(args: argparse.Namespace) -> int:
    console = Console()
    console.print("[bold cyan]Yubi VoiceSentinel — End-to-End Verification & 100k Scale Run[/bold cyan]")
    report = run_empirical_benchmark(
        eval_calls=args.eval_calls,
        scale_calls=args.scale_calls,
        chunk_size=args.chunk_size,
        report_path=args.report_out,
    )

    eval_table = Table(title="1. Out-of-Sample Adversarial & Invariant Evaluation")
    eval_table.add_column("Metric", style="bold")
    eval_table.add_column("Observed Value", justify="right")
    eval_table.add_row("Evaluated Out-of-Sample Calls", f"{report.eval_calls:,}")
    eval_table.add_row("Precision", f"{report.precision:.4f}")
    eval_table.add_row("Recall (TPR)", f"{report.recall:.4f}")
    eval_table.add_row("F1 Score", f"{report.f1:.4f}")
    eval_table.add_row("False Negative Rate (FNR)", f"{report.fnr:.4f}")
    eval_table.add_row("False Positive Rate (FPR)", f"{report.fpr:.4f}")
    eval_table.add_row("Fail-Closed Accuracy", f"{report.fail_closed_accuracy:.4f}")
    eval_table.add_row("Unredacted PII Leaks", str(report.pii_leakage_count))
    console.print(eval_table)

    scale_table = Table(title="2. 100,000-Call Daily Scale Benchmark")
    scale_table.add_column("Metric", style="bold")
    scale_table.add_column("Observed Value", justify="right")
    scale_table.add_row("Total Calls Audited", f"{report.scale_calls:,}")
    scale_table.add_row("Total Turns Verified", f"{report.scale_turns:,}")
    scale_table.add_row("Wall-Clock Elapsed", f"{report.scale_elapsed_sec:.3f} s")
    scale_table.add_row("Call Throughput", f"{report.scale_calls_per_sec:,.1f} calls/sec")
    scale_table.add_row("Turn Throughput", f"{report.scale_turns_per_sec:,.1f} turns/sec")
    scale_table.add_row("Per-Call Latency p50 / p95", f"{report.latency_p50_ms:.3f} ms / {report.latency_p95_ms:.3f} ms")
    scale_table.add_row("Per-Call Latency p99 / p99.9", f"{report.latency_p99_ms:.3f} ms / {report.latency_p999_ms:.3f} ms")
    scale_table.add_row("Hash-Chain Ledger Verified", "PASS" if report.ledger_chain_verified else "FAIL")
    console.print(scale_table)

    if report.pii_leakage_count > 0 or not report.ledger_chain_verified or report.fail_closed_accuracy < 1.0:
        console.print("[bold red]INVARIANT CHECK FAILED[/bold red]")
        return 1
    console.print("[bold green]ALL SAFETY & SCALE INVARIANTS VERIFIED[/bold green]")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run(
        "voice_audit.api:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice-audit", description="Yubi VoiceSentinel CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run end-to-end invariant validation and 100k-call benchmark")
    run_p.add_argument("--eval-calls", type=int, default=1500)
    run_p.add_argument("--scale-calls", type=int, default=100_000)
    run_p.add_argument("--chunk-size", type=int, default=2500)
    run_p.add_argument("--report-out", type=str, default="benchmark_report.json")
    run_p.set_defaults(func=_cmd_run)

    serve_p = sub.add_parser("serve", help="Start FastAPI service and live Audit Dashboard")
    serve_p.add_argument("--host", type=str, default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
