"""Aggregate reports (report.json, report.md) and CC0 per-trace labels (labels.jsonl.gz)."""

from __future__ import annotations

import datetime as dt
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from commons_waste.checks import BATCH_CLUSTER_MIN_SIZE, TraceMetrics

SCHEMA_VERSION = "0.1.0"
IMAGE_TOKEN_SENSITIVITY_PER_ATTACHMENT = 1_000
MAX_TRACES_PER_BATCH_CLUSTER = 3

ALLOWED_CC0_KEYS = frozenset(
    {
        "schema_version",
        "snapshot_utc",
        "trace_id",
        "harness",
        "model",
        "outcome",
        "batch_cluster_size",
        "assistant_turns",
        "tool_calls",
        "tool_results",
        "est_carried_tokens_total",
        "oversized_tool_results_2500tok",
        "oversized_tool_results_10000tok",
        "est_carried_tokens_oversized_tools",
        "est_carried_tokens_over_100k_cap",
        "duplicate_tool_calls",
        "est_carried_tokens_duplicate_tools",
        "error_tool_results",
        "error_retry_loops",
        "model_switches",
        "est_tokens_at_model_switches",
        "reasoning_logged",
        "est_reasoning_tokens",
        "est_visible_assistant_tokens",
        "attachment_count",
        "attachment_bytes",
    }
)


def _pct(num: float, denom: float) -> float:
    if denom <= 0:
        return 0.0
    return round((num / denom) * 100.0, 2)


def _median_int(values: list[int]) -> int:
    if not values:
        return 0
    return int(round(statistics.median(values)))


def _median_float(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(float(statistics.median(values)), 2)


def deduplicate_batches(
    metrics: list[TraceMetrics],
    max_per_cluster: int = MAX_TRACES_PER_BATCH_CLUSTER,
) -> list[TraceMetrics]:
    """Keep at most max_per_cluster traces per batch cluster (size >= 5), deterministically."""
    ordered = sorted(metrics, key=lambda m: m.trace_id)
    kept: list[TraceMetrics] = []
    cluster_seen: dict[str, int] = defaultdict(int)
    for m in ordered:
        if m.batch_cluster_hash and m.batch_cluster_size >= BATCH_CLUSTER_MIN_SIZE:
            if cluster_seen[m.batch_cluster_hash] >= max_per_cluster:
                continue
            cluster_seen[m.batch_cluster_hash] += 1
        kept.append(m)
    return kept


def aggregate_group(metrics: list[TraceMetrics]) -> dict[str, Any]:
    """Compute corpus-weighted totals and per-session medians for a group of traces."""
    n = len(metrics)
    if n == 0:
        return {"trace_count": 0}

    carried_total = sum(m.est_carried_tokens_total for m in metrics)
    tool_calls_total = sum(m.tool_calls for m in metrics)
    tool_results_total = sum(m.tool_results for m in metrics)
    tool_tokens_total = sum(m.est_tool_tokens_total for m in metrics)

    # Check 1: Oversized tool outputs
    sess_over_2500 = sum(1 for m in metrics if m.oversized_tool_results_2500tok > 0)
    sess_over_10000 = sum(1 for m in metrics if m.oversized_tool_results_10000tok > 0)
    res_2500_total = sum(m.oversized_tool_results_2500tok for m in metrics)
    res_10000_total = sum(m.oversized_tool_results_10000tok for m in metrics)
    tool_tokens_over_2500 = sum(m.est_tool_tokens_oversized_2500 for m in metrics)
    carried_over_2500 = sum(m.est_carried_tokens_oversized_tools for m in metrics)

    # Check 2: Context snowballing
    sess_over_100k = sum(1 for m in metrics if m.est_carried_tokens_over_100k_cap > 0)
    sess_over_100_turns = sum(1 for m in metrics if m.exceeds_100_turns)
    sess_over_200_turns = sum(1 for m in metrics if m.exceeds_200_turns)
    turns_over_100k_total = sum(m.turns_over_100k_cap for m in metrics)
    carried_over_100k = sum(m.est_carried_tokens_over_100k_cap for m in metrics)
    per_sess_snowball_shares = [
        _pct(m.est_carried_tokens_over_100k_cap, m.est_carried_tokens_total)
        for m in metrics
    ]

    # Check 3: Duplicate exact tool calls
    sess_with_dups = sum(1 for m in metrics if m.duplicate_tool_calls > 0)
    dups_total = sum(m.duplicate_tool_calls for m in metrics)
    dups_excl_polling = sum(m.duplicate_tool_calls_excl_polling for m in metrics)
    dup_res_tokens = sum(m.est_duplicate_tool_result_tokens for m in metrics)
    carried_dups = sum(m.est_carried_tokens_duplicate_tools for m in metrics)

    # Check 4: Tool error and retry loops
    sess_with_errors = sum(1 for m in metrics if m.error_tool_results > 0)
    errors_total = sum(m.error_tool_results for m in metrics)
    sess_with_retry_loops = sum(1 for m in metrics if m.error_retry_loops > 0)
    retry_loops_total = sum(m.error_retry_loops for m in metrics)
    carried_errors = sum(m.est_carried_tokens_error_tools for m in metrics)

    # Check 5: Mid-session model switching
    sess_with_switches = sum(1 for m in metrics if m.model_switches > 0)
    switches_total = sum(m.model_switches for m in metrics)
    tokens_at_switches = sum(m.est_tokens_at_model_switches for m in metrics)
    synthetic_total = sum(m.synthetic_messages for m in metrics)

    # Check 6: Reasoning-to-output bloat (only compare when >=50% of sessions log reasoning)
    sess_with_reasoning = sum(1 for m in metrics if m.reasoning_logged)
    reasoning_logged_share = sess_with_reasoning / n
    comparable = reasoning_logged_share >= 0.5
    reasoning_tokens_total = sum(m.est_reasoning_tokens for m in metrics)
    visible_tokens_total = sum(m.est_visible_assistant_tokens for m in metrics)
    reasoning_ratio = (
        round(reasoning_tokens_total / visible_tokens_total, 2)
        if comparable and visible_tokens_total > 0
        else None
    )
    sess_ratios = [
        m.est_reasoning_tokens / m.est_visible_assistant_tokens
        for m in metrics
        if m.reasoning_logged and m.est_visible_assistant_tokens > 0
    ]
    median_reasoning_ratio = _median_float(sess_ratios) if comparable and sess_ratios else None

    # Attachments
    sess_with_attachments = sum(1 for m in metrics if m.attachment_count > 0)
    attachment_count_total = sum(m.attachment_count for m in metrics)
    attachment_bytes_total = sum(m.attachment_bytes for m in metrics)

    return {
        "trace_count": n,
        "assistant_turns_total": sum(m.assistant_turns for m in metrics),
        "assistant_turns_median": _median_int([m.assistant_turns for m in metrics]),
        "tool_calls_total": tool_calls_total,
        "tool_results_total": tool_results_total,
        "est_carried_tokens_total": carried_total,
        "est_carried_tokens_median": _median_int([m.est_carried_tokens_total for m in metrics]),
        "oversized_tool_output": {
            "sessions_with_2500tok": sess_over_2500,
            "sessions_with_2500tok_pct": _pct(sess_over_2500, n),
            "sessions_with_10000tok": sess_over_10000,
            "sessions_with_10000tok_pct": _pct(sess_over_10000, n),
            "results_2500tok_total": res_2500_total,
            "results_10000tok_total": res_10000_total,
            "share_of_tool_tokens_pct": _pct(tool_tokens_over_2500, tool_tokens_total),
            "est_carried_tokens_oversized_tools": carried_over_2500,
            "share_of_carried_tokens_pct": _pct(carried_over_2500, carried_total),
        },
        "context_snowball": {
            "sessions_over_100k": sess_over_100k,
            "sessions_over_100k_pct": _pct(sess_over_100k, n),
            "sessions_over_100_turns": sess_over_100_turns,
            "sessions_over_100_turns_pct": _pct(sess_over_100_turns, n),
            "sessions_over_200_turns": sess_over_200_turns,
            "turns_over_100k_total": turns_over_100k_total,
            "est_carried_tokens_over_100k_cap": carried_over_100k,
            "share_of_carried_tokens_over_100k_pct": _pct(carried_over_100k, carried_total),
            "median_max_turn_est_tokens": _median_int([m.max_turn_est_tokens for m in metrics]),
            "median_session_over_100k_share_pct": _median_float(per_sess_snowball_shares),
        },
        "duplicate_tool_call": {
            "sessions_with_duplicates": sess_with_dups,
            "sessions_with_duplicates_pct": _pct(sess_with_dups, n),
            "duplicate_calls_total": dups_total,
            "duplicate_rate_pct": _pct(dups_total, tool_calls_total),
            "duplicate_calls_excl_polling_total": dups_excl_polling,
            "duplicate_rate_excl_polling_pct": _pct(dups_excl_polling, tool_calls_total),
            "est_duplicate_tool_result_tokens": dup_res_tokens,
            "est_carried_tokens_duplicate_tools": carried_dups,
            "share_of_carried_tokens_pct": _pct(carried_dups, carried_total),
        },
        "tool_error_retry": {
            "sessions_with_errors": sess_with_errors,
            "sessions_with_errors_pct": _pct(sess_with_errors, n),
            "error_results_total": errors_total,
            "error_rate_pct": _pct(errors_total, tool_results_total),
            "sessions_with_retry_loops": sess_with_retry_loops,
            "sessions_with_retry_loops_pct": _pct(sess_with_retry_loops, n),
            "retry_loops_total": retry_loops_total,
            "est_carried_tokens_error_tools": carried_errors,
            "share_of_carried_tokens_pct": _pct(carried_errors, carried_total),
        },
        "mid_session_model_switch": {
            "sessions_with_switches": sess_with_switches,
            "sessions_with_switches_pct": _pct(sess_with_switches, n),
            "switches_total": switches_total,
            "est_tokens_at_switches_total": tokens_at_switches,
            "synthetic_messages_total": synthetic_total,
        },
        "reasoning_bloat": {
            "sessions_with_reasoning": sess_with_reasoning,
            "reasoning_logged_share_pct": _pct(sess_with_reasoning, n),
            "comparable": comparable,
            "est_reasoning_tokens_total": reasoning_tokens_total,
            "est_visible_assistant_tokens_total": visible_tokens_total,
            "reasoning_to_visible_ratio": reasoning_ratio,
            "median_session_ratio": median_reasoning_ratio,
        },
        "attachments": {
            "sessions_with_attachments": sess_with_attachments,
            "attachment_count_total": attachment_count_total,
            "attachment_bytes_total": attachment_bytes_total,
            "est_image_tokens_sensitivity": attachment_count_total * IMAGE_TOKEN_SENSITIVITY_PER_ATTACHMENT,
        },
    }


def _build_view(metrics: list[TraceMetrics], min_model_n: int) -> dict[str, Any]:
    by_harness_groups: dict[str, list[TraceMetrics]] = defaultdict(list)
    by_model_groups: dict[str, list[TraceMetrics]] = defaultdict(list)
    by_hm_groups: dict[tuple[str, str], list[TraceMetrics]] = defaultdict(list)

    for m in metrics:
        by_harness_groups[m.harness].append(m)
        by_model_groups[m.model].append(m)
        by_hm_groups[(m.harness, m.model)].append(m)

    by_harness = {
        h: aggregate_group(rows)
        for h, rows in sorted(by_harness_groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    }

    by_model: dict[str, dict[str, Any]] = {}
    below_threshold_counts: dict[str, int] = {}
    for model, rows in sorted(by_model_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(rows) >= min_model_n:
            by_model[model] = aggregate_group(rows)
        else:
            below_threshold_counts[model] = len(rows)

    reasoning_pairs: list[dict[str, Any]] = []
    for (harness, model), rows in sorted(by_hm_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(rows) < 5:
            continue
        agg = aggregate_group(rows)
        rb = agg["reasoning_bloat"]
        if rb["comparable"] and rb["reasoning_to_visible_ratio"] is not None:
            reasoning_pairs.append(
                {
                    "harness": harness,
                    "model": model,
                    "trace_count": len(rows),
                    "reasoning_logged_share_pct": rb["reasoning_logged_share_pct"],
                    "reasoning_to_visible_ratio": rb["reasoning_to_visible_ratio"],
                    "median_session_ratio": rb["median_session_ratio"],
                }
            )

    return {
        "overall": aggregate_group(metrics),
        "by_harness": by_harness,
        "by_model": by_model,
        "by_model_below_threshold_counts": below_threshold_counts,
        "reasoning_comparable_pairs": reasoning_pairs,
    }


def build_report(
    metrics: list[TraceMetrics],
    snapshot_utc: str | None = None,
    token_estimator_method: str = "tiktoken:cl100k_base",
    min_model_n: int = 30,
    dedup_batches: bool = True,
    sync_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the complete aggregate report dictionary."""
    snap = snapshot_utc or (
        (sync_meta or {}).get("snapshot_utc")
        or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    cluster_sizes: dict[str, int] = {}
    for m in metrics:
        if m.batch_cluster_hash and m.batch_cluster_size >= BATCH_CLUSTER_MIN_SIZE:
            cluster_sizes[m.batch_cluster_hash] = m.batch_cluster_size

    deduped = deduplicate_batches(metrics) if dedup_batches else list(metrics)

    view_all = _build_view(metrics, min_model_n=min_model_n)
    view_dedup = _build_view(deduped, min_model_n=min_model_n)

    non_batch_models_30 = [
        model for model, grp in view_dedup["by_model"].items() if grp["trace_count"] >= 30
    ]
    opus_56_count = sum(1 for m in metrics if m.model == "claude-opus-5-6")

    return {
        "schema_version": SCHEMA_VERSION,
        "snapshot_utc": snap,
        "token_estimator": token_estimator_method,
        "min_model_n": min_model_n,
        "dedup_batches_enabled": dedup_batches,
        "batch_clusters": {
            "cluster_count": len(cluster_sizes),
            "traces_in_clusters": sum(cluster_sizes.values()),
            "largest_cluster_size": max(cluster_sizes.values(), default=0),
            "max_kept_per_cluster": MAX_TRACES_PER_BATCH_CLUSTER,
        },
        "launch_readiness": {
            "trace_count_all": len(metrics),
            "trace_count_dedup": len(deduped),
            "target_min_traces": 1000,
            "models_at_30_non_batch": len(non_batch_models_30),
            "target_min_models_at_30": 4,
            "opus_5_6_traces": opus_56_count,
            "target_opus_5_6_traces": 30,
            "ready_for_public_launch": (
                len(metrics) >= 1000
                and len(non_batch_models_30) >= 4
                and opus_56_count >= 30
            ),
        },
        "views": {
            "all": view_all,
            "dedup_batches": view_dedup,
        },
    }


def _fmt_int(val: int) -> str:
    return f"{int(val):,}"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "not measured"
    return f"{val:.1f}%"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a plain-English Markdown summary report with zero em dashes and zero $ signs."""
    all_v = report["views"]["all"]
    dedup_v = report["views"]["dedup_batches"]
    oa = all_v["overall"]
    od = dedup_v["overall"]
    bc = report["batch_clusters"]
    lr = report["launch_readiness"]
    bt = chr(96)

    lines: list[str] = []
    lines.append("# Commons Waste Report")
    lines.append("")
    lines.append(
        f"Snapshot UTC: {bt}{report['snapshot_utc']}{bt} | "
        f"Token estimator: {bt}{report['token_estimator']}{bt} (estimated tokens, not billed USD cost) | "
        f"Minimum model sample size: {bt}n >= {report['min_model_n']}{bt}."
    )
    lines.append("")
    lines.append("## Corpus Overview")
    lines.append("")
    lines.append(f"- **All traces:** {_fmt_int(oa['trace_count'])} traces across {_fmt_int(oa['assistant_turns_total'])} assistant turns ({_fmt_int(oa['est_carried_tokens_total'])} estimated carried tokens).")
    lines.append(f"- **Batch-deduplicated view (max {bc['max_kept_per_cluster']} per cluster of 5+):** {_fmt_int(od['trace_count'])} traces ({bc['cluster_count']} batch clusters found, {bc['traces_in_clusters']} traces in clusters, largest cluster {bc['largest_cluster_size']} traces).")
    lines.append(f"- **Image attachments (excluded from text token counts):** {_fmt_int(oa['attachments']['attachment_count_total'])} attachments ({oa['attachments']['attachment_bytes_total'] / (1024 * 1024):.1f} MB base64) across {oa['attachments']['sessions_with_attachments']} traces. Optional image-token sensitivity at 1,000 est. tokens per image: {_fmt_int(oa['attachments']['est_image_tokens_sensitivity'])} est. tokens.")
    lines.append("")
    lines.append("## All Traces vs Batch-Deduplicated Summary")
    lines.append("")
    lines.append("| Check | Metric | All traces | Batch-deduplicated |")
    lines.append("| --- | --- | ---: | ---: |")
    lines.append(
        f"| 1. Oversized tool outputs (>=2,500 est. tokens) | Sessions affected | "
        f"{_fmt_pct(oa['oversized_tool_output']['sessions_with_2500tok_pct'])} ({oa['oversized_tool_output']['sessions_with_2500tok']}/{oa['trace_count']}) | "
        f"{_fmt_pct(od['oversized_tool_output']['sessions_with_2500tok_pct'])} ({od['oversized_tool_output']['sessions_with_2500tok']}/{od['trace_count']}) |"
    )
    lines.append(
        f"| 1. Oversized tool outputs (>=2,500 est. tokens) | Share of carried context | "
        f"{_fmt_pct(oa['oversized_tool_output']['share_of_carried_tokens_pct'])} | "
        f"{_fmt_pct(od['oversized_tool_output']['share_of_carried_tokens_pct'])} |"
    )
    lines.append(
        f"| 2. Context snowballing (>100k est. tokens/turn) | Share of carried context over 100k | "
        f"{_fmt_pct(oa['context_snowball']['share_of_carried_tokens_over_100k_pct'])} ({oa['context_snowball']['sessions_over_100k']} sessions) | "
        f"{_fmt_pct(od['context_snowball']['share_of_carried_tokens_over_100k_pct'])} ({od['context_snowball']['sessions_over_100k']} sessions) |"
    )
    lines.append(
        f"| 2. Context snowballing (>100k est. tokens/turn) | Median session share over 100k | "
        f"{_fmt_pct(oa['context_snowball']['median_session_over_100k_share_pct'])} | "
        f"{_fmt_pct(od['context_snowball']['median_session_over_100k_share_pct'])} |"
    )
    lines.append(
        f"| 3. Duplicate exact tool calls | Duplicate call rate (all / excl. polling) | "
        f"{_fmt_pct(oa['duplicate_tool_call']['duplicate_rate_pct'])} / {_fmt_pct(oa['duplicate_tool_call']['duplicate_rate_excl_polling_pct'])} | "
        f"{_fmt_pct(od['duplicate_tool_call']['duplicate_rate_pct'])} / {_fmt_pct(od['duplicate_tool_call']['duplicate_rate_excl_polling_pct'])} |"
    )
    lines.append(
        f"| 4. Tool error and retry loops | Error rate / sessions with retry loops | "
        f"{_fmt_pct(oa['tool_error_retry']['error_rate_pct'])} / {_fmt_pct(oa['tool_error_retry']['sessions_with_retry_loops_pct'])} | "
        f"{_fmt_pct(od['tool_error_retry']['error_rate_pct'])} / {_fmt_pct(od['tool_error_retry']['sessions_with_retry_loops_pct'])} |"
    )
    lines.append(
        f"| 5. Mid-session model switching | Sessions with real model switches | "
        f"{_fmt_pct(oa['mid_session_model_switch']['sessions_with_switches_pct'])} ({oa['mid_session_model_switch']['sessions_with_switches']}/{oa['trace_count']}) | "
        f"{_fmt_pct(od['mid_session_model_switch']['sessions_with_switches_pct'])} ({od['mid_session_model_switch']['sessions_with_switches']}/{od['trace_count']}) |"
    )
    ra_str = (
        f"{oa['reasoning_bloat']['reasoning_to_visible_ratio']:.2f}x"
        if oa["reasoning_bloat"]["reasoning_to_visible_ratio"] is not None
        else "not comparable (<50% logged)"
    )
    rd_str = (
        f"{od['reasoning_bloat']['reasoning_to_visible_ratio']:.2f}x"
        if od["reasoning_bloat"]["reasoning_to_visible_ratio"] is not None
        else "not comparable (<50% logged)"
    )
    lines.append(
        f"| 6. Reasoning-to-output bloat | Reasoning / visible ratio (logged share) | "
        f"{ra_str} ({_fmt_pct(oa['reasoning_bloat']['reasoning_logged_share_pct'])}) | "
        f"{rd_str} ({_fmt_pct(od['reasoning_bloat']['reasoning_logged_share_pct'])}) |"
    )
    lines.append("")

    lines.append("## Breakdown by Harness (All Traces)")
    lines.append("")
    lines.append("| Harness | n | Median turns | Oversized tool carry | Over-100k carry | Dup tool calls | Tool error rate | Retry loop sessions |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for harness, grp in all_v["by_harness"].items():
        lines.append(
            f"| {bt}{harness}{bt} | {grp['trace_count']} | {grp['assistant_turns_median']} | "
            f"{_fmt_pct(grp['oversized_tool_output']['share_of_carried_tokens_pct'])} | "
            f"{_fmt_pct(grp['context_snowball']['share_of_carried_tokens_over_100k_pct'])} | "
            f"{_fmt_pct(grp['duplicate_tool_call']['duplicate_rate_pct'])} | "
            f"{_fmt_pct(grp['tool_error_retry']['error_rate_pct'])} | "
            f"{_fmt_pct(grp['tool_error_retry']['sessions_with_retry_loops_pct'])} |"
        )
    lines.append("")

    lines.append(f"## Breakdown by Normalized Model (n >= {report['min_model_n']}, All Traces)")
    lines.append("")
    if all_v["by_model"]:
        lines.append("| Model | n | Median turns | Oversized tool carry | Over-100k carry | Dup tool calls | Tool error rate | Reasoning ratio |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for model, grp in all_v["by_model"].items():
            rb = grp["reasoning_bloat"]
            r_disp = (
                f"{rb['reasoning_to_visible_ratio']:.2f}x"
                if rb["comparable"] and rb["reasoning_to_visible_ratio"] is not None
                else f"not comparable ({_fmt_pct(rb['reasoning_logged_share_pct'])} logged)"
            )
            lines.append(
                f"| {bt}{model}{bt} | {grp['trace_count']} | {grp['assistant_turns_median']} | "
                f"{_fmt_pct(grp['oversized_tool_output']['share_of_carried_tokens_pct'])} | "
                f"{_fmt_pct(grp['context_snowball']['share_of_carried_tokens_over_100k_pct'])} | "
                f"{_fmt_pct(grp['duplicate_tool_call']['duplicate_rate_pct'])} | "
                f"{_fmt_pct(grp['tool_error_retry']['error_rate_pct'])} | "
                f"{r_disp} |"
            )
    else:
        lines.append(f"No models met the minimum sample size of {bt}n >= {report['min_model_n']}{bt}.")
    lines.append("")

    if all_v["by_model_below_threshold_counts"]:
        below_n = len(all_v["by_model_below_threshold_counts"])
        opus_note = ""
        if "claude-opus-5-6" in all_v["by_model_below_threshold_counts"]:
            opus_note = f" (including {bt}claude-opus-5-6{bt} with {lr['opus_5_6_traces']} traces)"
        lines.append(
            f"Note: {below_n} additional normalized models had fewer than {report['min_model_n']} traces"
            f"{opus_note} and are excluded from model tables until sample size grows."
        )
        lines.append("")

    if all_v["reasoning_comparable_pairs"]:
        lines.append("## Reasoning-to-Output Ratio (Pairs with n >= 5 and >= 50% Reasoning Logged)")
        lines.append("")
        lines.append("| Harness | Model | n | Reasoning logged | Corpus ratio | Median session ratio |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for pair in all_v["reasoning_comparable_pairs"]:
            lines.append(
                f"| {bt}{pair['harness']}{bt} | {bt}{pair['model']}{bt} | {pair['trace_count']} | "
                f"{_fmt_pct(pair['reasoning_logged_share_pct'])} | "
                f"{pair['reasoning_to_visible_ratio']:.2f}x | "
                f"{pair['median_session_ratio']:.2f}x |"
            )
        lines.append("")

    lines.append("## Honest Caveats and Launch Threshold")
    lines.append("")
    lines.append(f"- **Estimated tokens, not billed cost:** {bt}commontraces.org{bt} strips provider {bt}usage{bt} objects, cache tokens, and timestamps. All token counts are estimated with {bt}{report['token_estimator']}{bt}. Billed USD cost is not measured.")
    lines.append("- **Sample bias:** Early public uploads contain automated batch loops and single-trace outliers. Always read the batch-deduplicated column and session medians alongside corpus totals.")
    if lr.get("ready_for_public_launch"):
        lines.append(
            f"- **Public launch threshold met:** the corpus has {lr['trace_count_all']:,} traces "
            f"(target {lr['target_min_traces']:,}), {lr['models_at_30_non_batch']} models with 30+ non-batch traces "
            f"(target {lr['target_min_models_at_30']}), and {lr['opus_5_6_traces']} Opus 5.6 traces "
            f"(target {lr['target_opus_5_6_traces']})."
        )
    else:
        lines.append(
            f"- **Public launch threshold:** Hold public league tables until the corpus reaches at least "
            f"{lr['target_min_traces']:,} diverse traces (currently {lr['trace_count_all']:,}), "
            f"at least {lr['target_min_models_at_30']} models with 30+ non-batch traces (currently {lr['models_at_30_non_batch']}), "
            f"and at least {lr['target_opus_5_6_traces']} Opus 5.6 traces (currently {lr['opus_5_6_traces']})."
        )
    lines.append("- **Privacy:** This report contains aggregate counts and percentages only. Zero raw trace text, titles, prompts, tool arguments, or file paths are stored or printed.")
    lines.append("")
    return "\n".join(lines)


def write_cc0_labels(
    metrics: list[TraceMetrics],
    out_path: Path,
    snapshot_utc: str,
    schema_version: str = SCHEMA_VERSION,
) -> int:
    """Write strictly numeric/categorical CC0-1.0 per-trace labels to labels.jsonl.gz."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(metrics, key=lambda m: m.trace_id)

    lines: list[str] = []
    for m in ordered:
        row = m.to_cc0_label(schema_version=schema_version, snapshot_utc=snapshot_utc)
        if set(row.keys()) != ALLOWED_CC0_KEYS:
            raise ValueError("CC0 label keys do not match allowed schema.")
        for key, val in row.items():
            if key in ("schema_version", "snapshot_utc", "trace_id", "harness", "model", "outcome"):
                if not isinstance(val, str):
                    raise ValueError(f"Expected string for {key}")
            elif key == "reasoning_logged":
                if not isinstance(val, bool):
                    raise ValueError("Expected bool for reasoning_logged")
            else:
                if not isinstance(val, int) or isinstance(val, bool):
                    raise ValueError(f"Expected int for {key}")
        lines.append(json.dumps(row, sort_keys=False, separators=(",", ":")))

    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    out_path.write_bytes(gzip.compress(payload))
    return len(ordered)


def write_outputs(
    metrics: list[TraceMetrics],
    out_dir: Path,
    snapshot_utc: str | None = None,
    token_estimator_method: str = "tiktoken:cl100k_base",
    min_model_n: int = 30,
    dedup_batches: bool = True,
    sync_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write report.json, report.md, and labels.jsonl.gz into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = build_report(
        metrics=metrics,
        snapshot_utc=snapshot_utc,
        token_estimator_method=token_estimator_method,
        min_model_n=min_model_n,
        dedup_batches=dedup_batches,
        sync_meta=sync_meta,
    )

    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    md = render_markdown_report(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    write_cc0_labels(
        metrics=metrics,
        out_path=out_dir / "labels.jsonl.gz",
        snapshot_utc=report["snapshot_utc"],
    )
    return report
