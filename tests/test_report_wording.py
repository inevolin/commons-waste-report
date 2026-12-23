"""Tests for report.md wording: excluded-models note and launch threshold line."""

from __future__ import annotations

import json

from commons_waste.adapter import TokenEstimator, parse_trace_bytes
from commons_waste.checks import analyze_trace
from commons_waste.report import build_report, render_markdown_report


def _m(tid: str, model: str):
    rows = [
        {"type": "session", "harness": "claude-code", "id": tid, "name": "s", "model": model},
        {"type": "message", "message": {"role": "user", "content": "go"}},
        {"type": "message", "message": {"role": "assistant", "content": "ok"}},
    ]
    raw = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
    return analyze_trace(parse_trace_bytes(raw, estimator=TokenEstimator(force_fallback=True)))


def _corpus(opus56: int, others: int = 0, n_other_models: int = 1):
    ms = [_m(f"o{i}", "claude-opus-5-6") for i in range(opus56)]
    for k in range(n_other_models):
        ms += [_m(f"x{k}_{i}", f"model-{k}") for i in range(others)]
    ms.append(_m("rare1", "rare-model"))
    return ms


def _md(ms):
    return render_markdown_report(build_report(ms, snapshot_utc="2026-12-23T00:00:00Z", min_model_n=30))


def test_opus56_below_threshold_is_named_in_excluded_note() -> None:
    md = _md(_corpus(opus56=8))
    note = [l for l in md.splitlines() if l.startswith("Note:")][0]
    assert "claude-opus-5-6" in note


def test_opus56_at_threshold_not_named_in_excluded_note() -> None:
    md = _md(_corpus(opus56=30))
    note = [l for l in md.splitlines() if l.startswith("Note:")][0]
    assert "claude-opus-5-6" not in note
    assert "| `claude-opus-5-6` | 30 |" in md


def test_launch_threshold_unmet_uses_hold_wording() -> None:
    md = _md(_corpus(opus56=30))
    assert "Hold public league tables until" in md
    assert "threshold met" not in md


def test_launch_threshold_met_wording() -> None:
    md = _md(_corpus(opus56=30, others=323, n_other_models=3))
    assert "Public launch threshold met:" in md
    assert "Hold public league tables" not in md
