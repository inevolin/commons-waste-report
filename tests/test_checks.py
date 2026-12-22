"""Unit tests for all 6 checks, batch deduplication, and sync takedown deletion."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from commons_waste.adapter import TokenEstimator, parse_trace_bytes
from commons_waste.checks import analyze_trace
from commons_waste.report import aggregate_group, deduplicate_batches
from commons_waste.sync import is_gzip_bytes, sync_corpus


def _trace_from_messages(
    messages: list[dict],
    trace_id: str = "t1",
    harness: str = "claude-code",
    model: str | None = "claude-opus-5-5",
    batch_cluster_hash: str | None = None,
    batch_cluster_size: int = 1,
):
    rows = [{"type": "session", "harness": harness, "id": trace_id, "name": "synthetic", "model": model}]
    for m in messages:
        rows.append({"type": "message", "message": m})
    raw = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    return parse_trace_bytes(
        raw,
        estimator=TokenEstimator(force_fallback=True),
        batch_cluster_hash=batch_cluster_hash,
        batch_cluster_size=batch_cluster_size,
    )


def test_check1_oversized_tool_output_and_carry() -> None:
    # With char_div_4 fallback: 12,000 chars -> 3,000 est. tokens (>= 2,500),
    # 44,000 chars -> 11,000 est. tokens (>= 10,000).
    t = _trace_from_messages(
        [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": "calling", "toolCalls": [{"id": "c1", "function": {"name": "bash", "arguments": "{}"}}]},
            {"role": "tool", "toolCallId": "c1", "content": "x" * 12_000},
            {"role": "assistant", "content": "turn 2", "toolCalls": [{"id": "c2", "function": {"name": "bash", "arguments": '{"a":1}'}}]},
            {"role": "tool", "toolCallId": "c2", "content": "y" * 44_000},
            {"role": "assistant", "content": "turn 3"},
        ]
    )
    m = analyze_trace(t)
    assert m.oversized_tool_results_2500tok == 2
    assert m.oversized_tool_results_10000tok == 1
    # First tool (3000 tok) carried for 2 remaining assistant turns -> 6000;
    # second tool (11000 tok) carried for 1 remaining assistant turn -> 11000.
    assert m.est_carried_tokens_oversized_tools == 17_000


def test_check2_context_snowball_over_100k() -> None:
    # Push cumulative context over 100,000 est. tokens (> 400,000 chars).
    t = _trace_from_messages(
        [
            {"role": "user", "content": "a" * 440_000},
            {"role": "assistant", "content": "ok 1"},
            {"role": "assistant", "content": "ok 2"},
        ]
    )
    m = analyze_trace(t)
    assert m.turns_over_100k_cap == 2
    assert m.est_carried_tokens_over_100k_cap > 200_000
    assert m.max_turn_est_tokens >= 110_000


def test_check3_duplicate_tool_calls_and_polling_split() -> None:
    t = _trace_from_messages(
        [
            {"role": "user", "content": "check"},
            {
                "role": "assistant",
                "content": "t1",
                "toolCalls": [
                    {"id": "c1", "function": {"name": "read_file", "arguments": '{"path":"a.py","line":1}'}},
                    {"id": "p1", "function": {"name": "poll", "arguments": '{"id":1}'}},
                ],
            },
            {"role": "tool", "toolCallId": "c1", "content": "ok" * 200},
            {"role": "tool", "toolCallId": "p1", "content": "running"},
            {
                "role": "assistant",
                "content": "t2",
                "toolCalls": [
                    {"id": "c2", "function": {"name": "read_file", "arguments": '{"line":1,"path":"a.py"}'}},
                    {"id": "p2", "function": {"name": "poll", "arguments": '{"id":1}'}},
                ],
            },
            {"role": "tool", "toolCallId": "c2", "content": "ok" * 200},
            {"role": "tool", "toolCallId": "p2", "content": "done"},
            {"role": "assistant", "content": "done"},
        ]
    )
    m = analyze_trace(t)
    assert m.duplicate_tool_calls == 2
    assert m.duplicate_tool_calls_excl_polling == 1
    assert m.est_carried_tokens_duplicate_tools > 0


def test_check4_tool_error_and_retry_loops() -> None:
    t = _trace_from_messages(
        [
            {"role": "user", "content": "test"},
            {"role": "assistant", "content": "t1", "toolCalls": [{"id": "c1", "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'}}]},
            {"role": "tool", "toolCallId": "c1", "content": "Command exited with 1\nTraceback (most recent call last):\nSyntaxError: bad"},
            {"role": "assistant", "content": "t2", "toolCalls": [{"id": "c2", "function": {"name": "bash", "arguments": '{"cmd":"pytest -q"}'}}]},
            {"role": "tool", "toolCallId": "c2", "content": "Permission denied: /tmp/foo"},
            {"role": "assistant", "content": "t3"},
        ]
    )
    m = analyze_trace(t)
    assert m.error_tool_results == 2
    assert m.error_retry_loops == 1
    assert m.est_carried_tokens_error_tools > 0


def test_check5_mid_session_model_switch_ignores_synthetic() -> None:
    t = _trace_from_messages(
        [
            {"role": "user", "content": "x" * 4000},
            {"role": "assistant", "content": "a1", "model": "claude-opus-5-5"},
            {"role": "assistant", "content": "err", "model": "<synthetic>"},
            {"role": "assistant", "content": "a2", "model": "claude-opus-5.5"},
            {"role": "assistant", "content": "a3", "model": "claude-sonnet-5-5"},
        ]
    )
    m = analyze_trace(t)
    assert m.synthetic_messages == 1
    # opus-5-5 -> <synthetic> ignored -> opus-5.5 normalized to opus-5-5 (no switch) -> sonnet-5-5 (1 switch)
    assert m.model_switches == 1
    assert m.est_tokens_at_model_switches >= 1000


def test_check6_reasoning_comparability_threshold() -> None:
    # 1 of 3 sessions logs reasoning (< 50%) -> not comparable.
    m_with = analyze_trace(
        _trace_from_messages(
            [{"role": "assistant", "content": "hello world", "reasoningContent": "deep thought " * 20}],
            trace_id="r1",
        )
    )
    m_without_1 = analyze_trace(_trace_from_messages([{"role": "assistant", "content": "hello"}], trace_id="r2"))
    m_without_2 = analyze_trace(_trace_from_messages([{"role": "assistant", "content": "hello"}], trace_id="r3"))

    agg_low = aggregate_group([m_with, m_without_1, m_without_2])
    assert agg_low["reasoning_bloat"]["comparable"] is False
    assert agg_low["reasoning_bloat"]["reasoning_to_visible_ratio"] is None

    # 2 of 2 sessions log reasoning (>= 50%) -> comparable.
    agg_high = aggregate_group([m_with, m_with])
    assert agg_high["reasoning_bloat"]["comparable"] is True
    assert agg_high["reasoning_bloat"]["reasoning_to_visible_ratio"] is not None
    assert agg_high["reasoning_bloat"]["reasoning_to_visible_ratio"] > 5.0


def test_batch_deduplication_caps_cluster_at_3() -> None:
    metrics = []
    for i in range(7):
        metrics.append(
            analyze_trace(
                _trace_from_messages(
                    [{"role": "assistant", "content": "ok"}],
                    trace_id=f"c_{i:02d}",
                    batch_cluster_hash="deadbeef12345678",
                    batch_cluster_size=7,
                )
            )
        )
    metrics.append(
        analyze_trace(
            _trace_from_messages([{"role": "assistant", "content": "ok"}], trace_id="unique_1")
        )
    )
    deduped = deduplicate_batches(metrics, max_per_cluster=3)
    assert len(deduped) == 4
    assert [m.trace_id for m in deduped] == ["c_00", "c_01", "c_02", "unique_1"]


def test_sync_handles_plain_vs_gzip_and_deletes_removed_traces(tmp_path: Path) -> None:
    # Pre-seed a stale trace that should be deleted when missing from index.
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    stale = traces_dir / "removed_trace_999.jsonl.gz"
    stale.write_bytes(gzip.compress(b'{"type":"session","id":"removed_trace_999"}\n'))

    index_rows = [
        {"id": "t_gz", "file": "https://example.test/t_gz.jsonl.gz"},
        {"id": "t_plain", "file": "https://example.test/t_plain.jsonl.gz"},
    ]
    index_bytes = ("\n".join(json.dumps(r) for r in index_rows) + "\n").encode("utf-8")
    t_gz_body = gzip.compress(b'{"type":"session","id":"t_gz"}\n')
    t_plain_body = b'{"type":"session","id":"t_plain"}\n'

    responses = {
        "https://example.test/index.jsonl.gz": gzip.compress(index_bytes),
        "https://example.test/t_gz.jsonl.gz": t_gz_body,
        "https://example.test/t_plain.jsonl.gz": t_plain_body,
    }

    meta = sync_corpus(
        out_dir=tmp_path,
        index_url="https://example.test/index.jsonl.gz",
        fetcher=lambda url, _timeout: responses[url],
    )

    assert not stale.exists()
    assert meta["removed_count"] == 1
    assert meta["downloaded_count"] == 2
    assert meta["trace_count"] == 2
    assert (tmp_path / "sync_meta.json").exists()
    # Both saved files should be valid gzip.
    assert is_gzip_bytes((traces_dir / "t_gz.jsonl.gz").read_bytes())
    assert is_gzip_bytes((traces_dir / "t_plain.jsonl.gz").read_bytes())
