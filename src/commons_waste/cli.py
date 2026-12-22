"""Command-line interface for commons-waste."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from commons_waste.adapter import load_corpus
from commons_waste.charts import generate_all_charts
from commons_waste.checks import analyze_trace
from commons_waste.report import write_outputs
from commons_waste.sync import DEFAULT_INDEX_URL, sync_corpus


def _cmd_sync(args: argparse.Namespace) -> int:
    meta = sync_corpus(
        out_dir=Path(args.out),
        index_url=args.index_url,
        timeout=args.timeout,
        max_workers=args.workers,
    )
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    traces, sync_meta, estimator = load_corpus(Path(args.data))
    metrics = [analyze_trace(t) for t in traces]
    report = write_outputs(
        metrics=metrics,
        out_dir=Path(args.out),
        token_estimator_method=estimator.method,
        min_model_n=args.min_model_n,
        dedup_batches=args.dedup_batches,
        sync_meta=sync_meta,
    )
    summary = {
        "snapshot_utc": report["snapshot_utc"],
        "token_estimator": report["token_estimator"],
        "trace_count_all": report["views"]["all"]["overall"]["trace_count"],
        "trace_count_dedup": report["views"]["dedup_batches"]["overall"]["trace_count"],
        "out_dir": str(Path(args.out)),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_charts(args: argparse.Namespace) -> int:
    report_path = Path(args.report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    created = generate_all_charts(report=report, out_dir=Path(args.out))
    print(json.dumps({"charts_written": len(created), "out_dir": str(Path(args.out))}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="commons-waste",
        description="Behavioral context-waste checks for public CC0 commontraces.org exports.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Sync index.jsonl.gz and traces, deleting removed trace IDs.")
    p_sync.add_argument("--out", required=True, help="Output directory for synced data (e.g. data/).")
    p_sync.add_argument("--index-url", default=DEFAULT_INDEX_URL, help="Index JSONL.gz URL.")
    p_sync.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    p_sync.add_argument("--workers", type=int, default=8, help="Concurrent download workers.")
    p_sync.set_defaults(func=_cmd_sync)

    p_analyze = sub.add_parser("analyze", help="Run all 6 checks and emit report.json, report.md, labels.jsonl.gz.")
    p_analyze.add_argument("--data", required=True, help="Directory with synced index.jsonl and traces/.")
    p_analyze.add_argument("--out", required=True, help="Output directory for reports and CC0 labels.")
    p_analyze.add_argument("--min-model-n", type=int, default=30, help="Minimum traces per model for model tables.")
    p_analyze.add_argument(
        "--dedup-batches",
        action="store_true",
        help="Compute batch-deduplicated sensitivity view (max 3 traces per batch cluster of 5+).",
    )
    p_analyze.set_defaults(func=_cmd_analyze)

    p_charts = sub.add_parser("charts", help="Generate SVG and PNG charts from report.json.")
    p_charts.add_argument("--report", required=True, help="Path to report.json.")
    p_charts.add_argument("--out", required=True, help="Output directory for figures.")
    p_charts.set_defaults(func=_cmd_charts)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
