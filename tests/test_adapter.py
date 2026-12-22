"""Unit tests for commons_waste.adapter (synthetic fixtures only)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from commons_waste.adapter import (
    TokenEstimator,
    canonical_tool_call_hash,
    load_corpus,
    normalize_model,
    normalize_session_model,
    parse_trace_bytes,
    title_prefix_hash,
)


def _make_jsonl(rows: list[dict]) -> bytes:
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")


def test_model_normalization() -> None:
    assert normalize_model("claude-opus-5.5") == "claude-opus-5-5"
    assert normalize_model("Claude-Sonnet-5.5") == "claude-sonnet-5-5"
    assert normalize_model("claude-opus-5-6") == "claude-opus-5-6"
    assert normalize_model("gpt-6.3-astra") == "gpt-6.3-astra"
    assert normalize_model("deepseek/deepseek-v4.1-flash") == "deepseek/deepseek-v4.1-flash"
    assert normalize_model(None) == "unknown"
    assert normalize_model("   ") == "unknown"
    assert normalize_model("<synthetic>") == "<synthetic>"
    assert normalize_session_model("<synthetic>") == "unknown"


def test_title_prefix_hash_and_clustering() -> None:
    h1 = title_prefix_hash("You are one iteration of a build loop #1")
    h2 = title_prefix_hash("you are one iteration of another run #2")
    assert h1 is not None
    assert h1 == h2
    assert title_prefix_hash("short title") is None
    assert title_prefix_hash(None) is None


def test_plain_and_gzipped_trace_parsing() -> None:
    rows = [
        {"type": "session", "harness": "claude-code", "id": "t1", "name": "demo", "model": "claude-opus-5.5"},
        {"type": "message", "message": {"role": "user", "content": "hello world"}},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": "checking files",
                "model": "claude-opus-5.5",
                "reasoningContent": "step by step thought",
                "attachments": [{"type": "image/png", "data": "A" * 4000}],
            },
        },
    ]
    plain = _make_jsonl(rows)
    gz = gzip.compress(plain)

    est = TokenEstimator(force_fallback=True)
    t_plain = parse_trace_bytes(plain, estimator=est)
    t_gz = parse_trace_bytes(gz, estimator=est)

    assert t_plain.model == "claude-opus-5-5"
    assert t_gz.model == "claude-opus-5-5"
    assert len(t_plain.messages) == 2
    assert len(t_gz.messages) == 2
    # Attachments are excluded from text token count and tracked separately.
    assistant_msg = t_plain.messages[1]
    assert assistant_msg.content_est_tokens < 20
    assert assistant_msg.attachment_count == 1
    assert assistant_msg.attachment_bytes == 4000


def test_null_model_falls_back_to_unknown() -> None:
    rows = [
        {"type": "session", "harness": "codex", "id": "t_null", "name": "x", "model": None},
        {"type": "message", "message": {"role": "user", "content": "ping"}},
    ]
    est = TokenEstimator(force_fallback=True)
    t = parse_trace_bytes(_make_jsonl(rows), estimator=est)
    assert t.model == "unknown"


def test_canonical_tool_call_hash_ignores_json_key_order() -> None:
    h1 = canonical_tool_call_hash("Read", '{"b": 2, "a": 1}')
    h2 = canonical_tool_call_hash("read", '{"a":1,"b":2}')
    assert h1 == h2


def test_load_corpus_flags_batch_clusters(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    index_lines = []
    for i in range(6):
        tid = f"b{i}"
        index_lines.append(
            json.dumps(
                {
                    "id": tid,
                    "title": f"Automated loop prompt template run number {i}",
                    "harness": "claude-code",
                    "model": "claude-opus-5-5",
                    "outcome": "unsure",
                }
            )
        )
        rows = [
            {"type": "session", "harness": "claude-code", "id": tid, "name": "x", "model": "claude-opus-5-5"},
            {"type": "message", "message": {"role": "user", "content": "go"}},
            {"type": "message", "message": {"role": "assistant", "content": "done"}},
        ]
        (traces_dir / f"{tid}.jsonl.gz").write_bytes(gzip.compress(_make_jsonl(rows)))

    (tmp_path / "index.jsonl").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    traces, _, _ = load_corpus(tmp_path, estimator=TokenEstimator(force_fallback=True))
    assert len(traces) == 6
    assert all(t.batch_cluster_size == 6 for t in traces)
    assert all(t.batch_cluster_hash is not None for t in traces)
