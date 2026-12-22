# Commons Waste Report

Behavioral context-waste checks for public CC0 coding-agent traces from [commontraces.org](https://commontraces.org/).

![Context-waste patterns in public coding-agent traces](figures/hero_waste_overview.png)

## Four One-Line Findings (22 Dec 2026 Snapshot, n=464)

1. **Oversized tool outputs hit 74.1% of sessions** (66.6% after batch deduplication) and make up **22.8% of all carried context** across remaining turns.
2. **Context snowballing concentrates waste in long runs:** 83.3% of all carried context happens in turns above 100k estimated tokens (85.9% batch-deduplicated), even though the median session has 0.0% above 100k.
3. **Tool errors happen in 64.2% of sessions** (5.2% of all tool results), and **52.8% of sessions hit a retry loop** (55.1% batch-deduplicated).
4. **Duplicate exact tool calls occur in 22.6% of sessions** (2.9% of all calls overall, jumping to 13.7% on `openclaw`), while mid-session model switches appear in 2.2% of sessions.

> **Early snapshot caveat:** This snapshot has 464 traces (332 after capping batch clusters of 5+ traces at 3 each) and only 8 `claude-opus-5-6` traces. Public league tables and model comparisons should wait until `commontraces.org` reaches 1,000+ diverse traces and 30+ non-batch traces per compared model.

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 1. Sync public CC0 index and traces (deletes any trace removed upstream)
.venv/bin/commons-waste sync --out data/

# 2. Run all 6 checks, aggregate reports, and CC0 numeric labels
.venv/bin/commons-waste analyze --data data/ --out out/ --dedup-batches

# 3. Generate SVG and PNG charts
.venv/bin/commons-waste charts --report out/report.json --out out/figures/
```

## What It Measures

`commontraces.org` exports Hugging Face normalized trace JSONL and strips provider `usage` objects, cache read/write counts, and timestamps. Because billed tokens and wall-clock breaks are absent, this CLI measures six behavioral context-waste signals using `tiktoken` (`cl100k_base`) with a `len(text) / 4` fallback. Every token metric is labeled as estimated tokens. Billed USD cost is not measured.

1. **Oversized tool outputs (`oversized_tool_output`):** Flags tool results >= 2,500 and >= 10,000 estimated tokens and measures carried waste (`tool_est_tokens * remaining_assistant_turns`).
2. **Context snowballing (`context_snowball`):** Tracks cumulative carried context per assistant turn above 100,000 estimated tokens and sessions past 100 or 200 turns.
3. **Duplicate exact tool calls (`duplicate_tool_call`):** Canonicalizes `(tool_name, arguments)` to count exact repeats within a session, reporting both all calls and polling-excluded calls.
4. **Tool error and retry loops (`tool_error_retry`):** Detects common error signatures in tool results and flags retry loops (>= 2 consecutive errors or >= 3 calls to the same tool within 4 turns after an error).
5. **Mid-session model switching (`mid_session_model_switch`):** Counts real transitions in `message.model` across assistant turns (ignoring `<synthetic>`) and estimates carried context at each switch point.
6. **Reasoning-to-output bloat (`reasoning_bloat`):** Compares estimated reasoning tokens to visible assistant tokens only for groups where reasoning is logged in at least 50% of sessions.

## Privacy and License

- **Strict privacy:** Raw trace text, titles, prompts, tool arguments, and file paths are never written to `report.json`, `report.md`, charts, or `labels.jsonl.gz`. Raw synced traces in `data/` and generated outputs in `out/` are gitignored.
- **Takedown support:** Every `commons-waste sync` run deletes any local trace file whose ID is no longer listed in the latest `index.jsonl.gz`.
- **License:** Code is MIT licensed (Ilja Nevolin, [nevolin.be](https://nevolin.be)). Generated per-trace numeric labels (`labels.jsonl.gz`) are dedicated to the public domain under CC0 1.0 Universal.
