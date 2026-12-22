"""Clean editorial matplotlib charts (SVG + PNG) for Commons Waste Report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Warm editorial palette matching nevolin.be
BG_COLOR = "#FAF9F5"
INK_DARK = "#2D2B22"
INK_MUTED = "#6E6B62"
AXIS_LINE = "#D8D5CC"
TERRACOTTA = "#D97757"
TERRACOTTA_SOFT = "#E7B19D"
SAGE_DARK = "#4E5D55"
WARM_GREY = "#8F8D84"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": BG_COLOR,
            "savefig.facecolor": BG_COLOR,
            "text.color": INK_DARK,
            "axes.labelcolor": INK_DARK,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_DARK,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": AXIS_LINE,
            "axes.linewidth": 0.9,
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=180, bbox_inches="tight", pad_inches=0.28)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)
    return [png_path, svg_path]


def _style_horizontal_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color(AXIS_LINE)
    ax.xaxis.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=10)


def _footnote(fig: plt.Figure, text: str) -> None:
    fig.text(
        0.02,
        0.01,
        text,
        fontsize=8.2,
        color=INK_MUTED,
        ha="left",
        va="bottom",
    )


def plot_hero_overview(report: dict[str, Any], out_dir: Path) -> list[Path]:
    """Hero chart: All traces vs Batch-deduplicated across the 6 context-waste checks."""
    oa = report["views"]["all"]["overall"]
    od = report["views"]["dedup_batches"]["overall"]
    n_all = oa["trace_count"]
    n_dedup = od["trace_count"]
    snap = str(report.get("snapshot_utc", ""))[:10]

    rows = [
        (
            "Oversized tool outputs\n(sessions >= 2.5k est. tok)",
            oa["oversized_tool_output"]["sessions_with_2500tok_pct"],
            od["oversized_tool_output"]["sessions_with_2500tok_pct"],
        ),
        (
            "Snowballing > 100k est. tok\n(share of carried context)",
            oa["context_snowball"]["share_of_carried_tokens_over_100k_pct"],
            od["context_snowball"]["share_of_carried_tokens_over_100k_pct"],
        ),
        (
            "Tool errors in session\n(sessions with >= 1 error)",
            oa["tool_error_retry"]["sessions_with_errors_pct"],
            od["tool_error_retry"]["sessions_with_errors_pct"],
        ),
        (
            "Duplicate exact tool calls\n(sessions with >= 1 repeat)",
            oa["duplicate_tool_call"]["sessions_with_duplicates_pct"],
            od["duplicate_tool_call"]["sessions_with_duplicates_pct"],
        ),
        (
            "Oversized tool outputs\n(share of carried context)",
            oa["oversized_tool_output"]["share_of_carried_tokens_pct"],
            od["oversized_tool_output"]["share_of_carried_tokens_pct"],
        ),
        (
            "Mid-session model switches\n(sessions with >= 1 switch)",
            oa["mid_session_model_switch"]["sessions_with_switches_pct"],
            od["mid_session_model_switch"]["sessions_with_switches_pct"],
        ),
    ]

    labels = [r[0] for r in rows]
    vals_all = [r[1] for r in rows]
    vals_dedup = [r[2] for r in rows]

    y = np.arange(len(labels))
    bar_h = 0.34

    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    fig.subplots_adjust(left=0.31, right=0.88, top=0.78, bottom=0.13)

    bars_all = ax.barh(
        y - bar_h / 2,
        vals_all,
        height=bar_h,
        color=TERRACOTTA,
        label=f"All traces (n={n_all})",
    )
    bars_dedup = ax.barh(
        y + bar_h / 2,
        vals_dedup,
        height=bar_h,
        color=SAGE_DARK,
        label=f"Batch-deduplicated, max 3/cluster (n={n_dedup})",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    _style_horizontal_axes(ax)

    max_v = max(max(vals_all, default=0.0), max(vals_dedup, default=0.0), 10.0)
    ax.set_xlim(0, max_v * 1.24)

    for bar, val in zip(bars_all, vals_all):
        ax.text(
            val + max_v * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=TERRACOTTA,
        )
    for bar, val in zip(bars_dedup, vals_dedup):
        ax.text(
            val + max_v * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=SAGE_DARK,
        )

    fig.suptitle(
        "Context-waste patterns in public coding-agent traces",
        fontsize=14,
        fontweight="bold",
        x=0.02,
        y=0.95,
        ha="left",
        color=INK_DARK,
    )
    fig.text(
        0.02,
        0.885,
        f"All traces (n={n_all}) vs batch-deduplicated sensitivity view (n={n_dedup}), commontraces.org snapshot {snap}",
        fontsize=9.5,
        color=INK_MUTED,
        ha="left",
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.11),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    _footnote(
        fig,
        f"Source: commontraces.org CC0 snapshot ({snap}). Tokens estimated with {report.get('token_estimator', 'tiktoken')}; billed USD cost is not measured. nevolin.be",
    )
    return _save_both(fig, out_dir, "hero_waste_overview")


def _plot_harness_bar_chart(
    report: dict[str, Any],
    out_dir: Path,
    stem: str,
    title: str,
    subtitle: str,
    metric_fn,
    overall_value: float,
    overall_label: str,
    footnote_extra: str,
    bar_color: str = TERRACOTTA,
) -> list[Path]:
    by_h = report["views"]["all"]["by_harness"]
    items = []
    for h, grp in by_h.items():
        items.append((h, grp["trace_count"], float(metric_fn(grp))))
    items.sort(key=lambda x: (-x[2], -x[1], x[0]))

    labels = [f"{h} (n={n})" for h, n, _ in items]
    values = [v for _, _, v in items]

    fig_h = max(4.3, 0.60 * len(items) + 1.9)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))
    fig.subplots_adjust(left=0.25, right=0.88, top=0.78, bottom=0.16)

    y = np.arange(len(labels))
    colors = [bar_color if v >= overall_value else WARM_GREY for v in values]
    bars = ax.barh(y, values, height=0.56, color=colors, zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    _style_horizontal_axes(ax)

    max_v = max(max(values, default=0.0), overall_value, 5.0)
    ax.set_xlim(0, max_v * 1.28)

    if overall_value > 0:
        ax.axvline(overall_value, color=INK_DARK, linestyle="--", linewidth=1.0, alpha=0.45, zorder=1)
        ax.text(
            overall_value,
            -0.65,
            overall_label,
            fontsize=8.6,
            color=INK_DARK,
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_COLOR, edgecolor="none", alpha=0.9),
        )

    for bar, val, col in zip(bars, values, colors):
        ax.text(
            val + max_v * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=col if col != WARM_GREY else INK_DARK,
            zorder=4,
            bbox=dict(boxstyle="round,pad=0.14", facecolor=BG_COLOR, edgecolor="none", alpha=0.92),
        )

    fig.suptitle(title, fontsize=13.5, fontweight="bold", x=0.02, y=0.95, ha="left", color=INK_DARK)
    fig.text(0.02, 0.875, subtitle, fontsize=9.3, color=INK_MUTED, ha="left")
    snap = str(report.get("snapshot_utc", ""))[:10]
    _footnote(fig, f"Source: commontraces.org CC0 snapshot ({snap}). {footnote_extra} nevolin.be")
    return _save_both(fig, out_dir, stem)


def plot_oversized_tool_outputs(report: dict[str, Any], out_dir: Path) -> list[Path]:
    oa = report["views"]["all"]["overall"]
    ov = oa["oversized_tool_output"]["share_of_carried_tokens_pct"]
    return _plot_harness_bar_chart(
        report=report,
        out_dir=out_dir,
        stem="oversized_tool_outputs",
        title="Oversized tool outputs: share of carried context by harness",
        subtitle=f"Tool results >= 2,500 est. tokens carried across remaining turns (all traces, n={oa['trace_count']})",
        metric_fn=lambda g: g["oversized_tool_output"]["share_of_carried_tokens_pct"],
        overall_value=ov,
        overall_label=f"Corpus avg: {ov:.1f}%",
        footnote_extra="Estimated tokens via tiktoken/fallback; orange bars are at or above corpus average.",
        bar_color=TERRACOTTA,
    )


def plot_context_snowball(report: dict[str, Any], out_dir: Path) -> list[Path]:
    oa = report["views"]["all"]["overall"]
    ov = oa["context_snowball"]["share_of_carried_tokens_over_100k_pct"]
    med = oa["context_snowball"]["median_session_over_100k_share_pct"]
    return _plot_harness_bar_chart(
        report=report,
        out_dir=out_dir,
        stem="context_snowball",
        title="Context snowballing: share of carried context above 100k est. tokens",
        subtitle=f"Corpus share: {ov:.1f}% ({oa['context_snowball']['sessions_over_100k']}/{oa['trace_count']} sessions), median session share: {med:.1f}%",
        metric_fn=lambda g: g["context_snowball"]["share_of_carried_tokens_over_100k_pct"],
        overall_value=ov,
        overall_label=f"Corpus share: {ov:.1f}%",
        footnote_extra="High corpus share with 0% median shows heavy concentration in long outlier sessions.",
        bar_color=TERRACOTTA,
    )


def plot_duplicate_tool_calls(report: dict[str, Any], out_dir: Path) -> list[Path]:
    oa = report["views"]["all"]["overall"]
    ov = oa["duplicate_tool_call"]["duplicate_rate_pct"]
    ov_np = oa["duplicate_tool_call"]["duplicate_rate_excl_polling_pct"]
    return _plot_harness_bar_chart(
        report=report,
        out_dir=out_dir,
        stem="duplicate_tool_calls",
        title="Duplicate exact tool calls: repeat rate by harness",
        subtitle=f"Identical (tool, arguments) repeated within a session (overall: {ov:.1f}% all, {ov_np:.1f}% excl. polling)",
        metric_fn=lambda g: g["duplicate_tool_call"]["duplicate_rate_pct"],
        overall_value=ov,
        overall_label=f"Overall: {ov:.1f}%",
        footnote_extra="Exact match after JSON argument canonicalization.",
        bar_color=SAGE_DARK,
    )


def plot_tool_error_retry(report: dict[str, Any], out_dir: Path) -> list[Path]:
    oa = report["views"]["all"]["overall"]
    by_h = report["views"]["all"]["by_harness"]
    items = []
    for h, grp in by_h.items():
        items.append(
            (
                h,
                grp["trace_count"],
                float(grp["tool_error_retry"]["error_rate_pct"]),
                float(grp["tool_error_retry"]["sessions_with_retry_loops_pct"]),
            )
        )
    items.sort(key=lambda x: (-x[3], -x[2], x[0]))

    labels = [f"{h} (n={n})" for h, n, _, _ in items]
    err_rates = [x[2] for x in items]
    loop_rates = [x[3] for x in items]

    fig_h = max(4.8, 0.70 * len(items) + 1.9)
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    fig.subplots_adjust(left=0.25, right=0.88, top=0.77, bottom=0.14)

    y = np.arange(len(labels))
    bar_h = 0.34
    bars_loop = ax.barh(y - bar_h / 2, loop_rates, height=bar_h, color=TERRACOTTA, label="Sessions with retry loops (%)")
    bars_err = ax.barh(y + bar_h / 2, err_rates, height=bar_h, color=SAGE_DARK, label="Tool results with error (%)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    _style_horizontal_axes(ax)

    max_v = max(max(loop_rates, default=0.0), max(err_rates, default=0.0), 10.0)
    ax.set_xlim(0, max_v * 1.24)

    for bar, val in zip(bars_loop, loop_rates):
        ax.text(
            val + max_v * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=TERRACOTTA,
        )
    for bar, val in zip(bars_err, err_rates):
        ax.text(
            val + max_v * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=SAGE_DARK,
        )

    fig.suptitle(
        "Tool error rates and retry loops by harness",
        fontsize=13.5,
        fontweight="bold",
        x=0.02,
        y=0.95,
        ha="left",
        color=INK_DARK,
    )
    fig.text(
        0.02,
        0.875,
        f"Overall: {oa['tool_error_retry']['error_rate_pct']:.1f}% error tool results, {oa['tool_error_retry']['sessions_with_retry_loops_pct']:.1f}% sessions with retry loops (n={oa['trace_count']})",
        fontsize=9.3,
        color=INK_MUTED,
        ha="left",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.11), ncol=2, frameon=False, fontsize=9)
    snap = str(report.get("snapshot_utc", ""))[:10]
    _footnote(
        fig,
        f"Source: commontraces.org CC0 snapshot ({snap}). Retry loop: >= 2 consecutive errors or >= 3 calls to same tool within 4 turns of an error. nevolin.be",
    )
    return _save_both(fig, out_dir, "tool_error_retry")


def plot_reasoning_bloat(report: dict[str, Any], out_dir: Path) -> list[Path]:
    """Reasoning-to-visible output ratio for harness+model pairs with >=50% reasoning logged."""
    pairs = list(report["views"]["all"].get("reasoning_comparable_pairs", []))
    pairs.sort(key=lambda p: (-float(p["reasoning_to_visible_ratio"]), -int(p["trace_count"])))

    fig_h = max(4.3, 0.56 * max(len(pairs), 2) + 1.9)
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    top_margin = 0.86 if len(pairs) >= 8 else 0.79
    fig.subplots_adjust(left=0.34, right=0.88, top=top_margin, bottom=0.10)

    if not pairs:
        ax.text(
            0.5,
            0.5,
            "No harness+model pairs met the >= 50% reasoning-logged threshold (n >= 5).",
            ha="center",
            va="center",
            fontsize=10.5,
            color=INK_MUTED,
            transform=ax.transAxes,
        )
        ax.axis("off")
    else:
        labels = [f"{p['model']}\n({p['harness']}, n={p['trace_count']})" for p in pairs]
        ratios = [float(p["reasoning_to_visible_ratio"]) for p in pairs]
        y = np.arange(len(labels))
        colors = [TERRACOTTA if r >= 2.0 else SAGE_DARK for r in ratios]
        bars = ax.barh(y, ratios, height=0.56, color=colors)

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9.2)
        ax.invert_yaxis()
        _style_horizontal_axes(ax)

        max_v = max(ratios, default=1.0)
        ax.set_xlim(0, max_v * 1.25)

        for bar, val, col in zip(bars, ratios, colors):
            ax.text(
                val + max_v * 0.018,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}x",
                va="center",
                ha="left",
                fontsize=9.5,
                fontweight="bold",
                color=col,
            )

    title_y = 0.96 if len(pairs) >= 8 else 0.95
    sub_y = 0.915 if len(pairs) >= 8 else 0.875
    fig.suptitle(
        "Reasoning-to-visible output ratio (comparable pairs only)",
        fontsize=13.5,
        fontweight="bold",
        x=0.02,
        y=title_y,
        ha="left",
        color=INK_DARK,
    )
    fig.text(
        0.02,
        sub_y,
        "Estimated reasoning tokens divided by visible assistant tokens; only pairs with >= 50% reasoning logged (n >= 5)",
        fontsize=9.2,
        color=INK_MUTED,
        ha="left",
    )
    snap = str(report.get("snapshot_utc", ""))[:10]
    _footnote(
        fig,
        f"Source: commontraces.org CC0 snapshot ({snap}). Harnesses that strip thinking blocks are excluded so they are not shown as 0x. nevolin.be",
    )
    return _save_both(fig, out_dir, "reasoning_bloat")


def generate_all_charts(report: dict[str, Any], out_dir: Path) -> list[Path]:
    """Generate the hero chart and 5 per-anti-pattern charts (SVG + PNG)."""
    _apply_style()
    out_dir = Path(out_dir)
    created: list[Path] = []
    created.extend(plot_hero_overview(report, out_dir))
    created.extend(plot_oversized_tool_outputs(report, out_dir))
    created.extend(plot_context_snowball(report, out_dir))
    created.extend(plot_duplicate_tool_calls(report, out_dir))
    created.extend(plot_tool_error_retry(report, out_dir))
    created.extend(plot_reasoning_bloat(report, out_dir))
    return created
