"""Canary privacy and copy-rule tests for Commons Waste Report."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

from commons_waste.adapter import TokenEstimator, load_corpus
from commons_waste.charts import generate_all_charts
from commons_waste.checks import analyze_trace
from commons_waste.report import ALLOWED_CC0_KEYS, write_outputs

CANARIES = [
    "CANARY_TITLE_ALPHA_991",
    "CANARY_PROMPT_SECRET_442",
    "CANARY_TOOL_ARG_KEY_773",
    "CANARY_TOOL_OUTPUT_PATH_884",
    "CANARY_REASONING_TOKEN_556",
    "CANARY_ASSISTANT_TEXT_667",
    "/Users/fakeuser/private-project/secret.env",
    "db.corp.internal",
]


def test_zero_canary_leaks_and_clean_copy(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    traces_dir = data_dir / "traces"
    out_dir = tmp_path / "out"
    fig_dir = out_dir / "figures"
    traces_dir.mkdir(parents=True)

    index_row = {
        "id": "canary01",
        "title": f"Fix bug in {CANARIES[0]} on {CANARIES[7]}",
        "harness": "claude-code",
        "model": "claude-opus-5-5",
        "outcome": "worked",
    }
    (data_dir / "index.jsonl").write_text(json.dumps(index_row) + "\n", encoding="utf-8")

    trace_rows = [
        {"type": "session", "harness": "claude-code", "id": "canary01", "name": CANARIES[0], "model": "claude-opus-5-5"},
        {"type": "message", "message": {"role": "user", "content": f"Please inspect {CANARIES[1]} at {CANARIES[6]}"}},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": f"Checking {CANARIES[5]}",
                "model": "claude-opus-5-5",
                "reasoningContent": f"Thinking about {CANARIES[4]}",
                "toolCalls": [
                    {
                        "id": "call_1",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"cmd": f"cat {CANARIES[6]} # {CANARIES[2]}"}),
                        },
                    }
                ],
            },
        },
        {
            "type": "message",
            "message": {
                "role": "tool",
                "toolCallId": "call_1",
                "content": f"Command exited with 1\n{CANARIES[3]} on {CANARIES[7]}\n" + ("z" * 12_000),
            },
        },
        {"type": "message", "message": {"role": "assistant", "content": "Done", "model": "claude-sonnet-5-5"}},
    ]
    raw_trace = ("\n".join(json.dumps(r) for r in trace_rows) + "\n").encode("utf-8")
    (traces_dir / "canary01.jsonl.gz").write_bytes(gzip.compress(raw_trace))

    traces, sync_meta, estimator = load_corpus(data_dir, estimator=TokenEstimator(force_fallback=True))
    metrics = [analyze_trace(t) for t in traces]
    report = write_outputs(
        metrics=metrics,
        out_dir=out_dir,
        snapshot_utc="2026-12-22T12:00:00Z",
        token_estimator_method=estimator.method,
        min_model_n=1,
        dedup_batches=True,
        sync_meta=sync_meta,
    )
    generate_all_charts(report, fig_dir)

    report_json_text = (out_dir / "report.json").read_text(encoding="utf-8")
    report_md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    labels_text = gzip.decompress((out_dir / "labels.jsonl.gz").read_bytes()).decode("utf-8")
    svg_texts = [p.read_text(encoding="utf-8") for p in fig_dir.glob("*.svg")]

    all_outputs = [("report.json", report_json_text), ("report.md", report_md_text), ("labels.jsonl.gz", labels_text)]
    all_outputs.extend((f"svg_{i}", txt) for i, txt in enumerate(svg_texts))

    for name, content in all_outputs:
        for canary in CANARIES:
            assert canary not in content, f"Privacy leak: {canary} found in {name}"

    # Verify exact CC0 schema keys and types.
    label_rows = [json.loads(line) for line in labels_text.splitlines() if line.strip()]
    assert len(label_rows) == 1
    assert set(label_rows[0].keys()) == ALLOWED_CC0_KEYS

    # Copy rules: zero em dashes and zero $ before numbers in report.md and SVGs.
    assert "\u2014" not in report_md_text, "Em dash found in report.md"
    assert not re.search(r"\$\s*\d", report_md_text), "Dollar sign before number found in report.md"
    for i, txt in enumerate(svg_texts):
        assert "\u2014" not in txt, f"Em dash found in svg_{i}"
        assert not re.search(r"\$\s*\d", txt), f"Dollar sign before number found in svg_{i}"
