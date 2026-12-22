"""Adapter from commontraces.org Hugging Face JSONL traces to unified trace records."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from commons_waste.sync import decode_maybe_gzip

_CLAUDE_DOT_RE = re.compile(r"^(claude-[a-z-]+-)(\d+)\.(\d+)(.*)$")
_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_model(raw: str | None) -> str:
    """Normalize model identifiers, unifying dot vs hyphen Claude aliases."""
    if raw is None:
        return "unknown"
    cleaned = str(raw).strip().lower()
    if not cleaned:
        return "unknown"
    if cleaned == "<synthetic>":
        return "<synthetic>"
    match = _CLAUDE_DOT_RE.match(cleaned)
    if match:
        return f"{match.group(1)}{match.group(2)}-{match.group(3)}{match.group(4)}"
    return cleaned


def normalize_session_model(raw: str | None) -> str:
    """Normalize a session-level model identifier (never returning <synthetic>)."""
    norm = normalize_model(raw)
    return "unknown" if norm == "<synthetic>" else norm


def title_prefix_hash(title: str | None) -> str | None:
    """Hash the normalized 5-word prefix of a trace title without keeping raw text."""
    if not title:
        return None
    words = _WORD_RE.findall(str(title).lower())[:5]
    if len(words) < 3:
        return None
    prefix = " ".join(words)
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]


def canonical_tool_call_hash(tool_name: str, arguments: Any) -> str:
    """Return a deterministic hash for (tool_name, canonical_arguments)."""
    norm_name = str(tool_name or "").strip().lower()
    if isinstance(arguments, str):
        raw_args = arguments.strip()
        try:
            parsed = json.loads(raw_args)
            canon_args = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        except Exception:
            canon_args = raw_args
    elif arguments is None:
        canon_args = ""
    else:
        try:
            canon_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        except Exception:
            canon_args = str(arguments).strip()
    payload = f"{norm_name}\x00{canon_args}".encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()


class TokenEstimator:
    """Transparent token estimator using tiktoken cl100k_base with len/4 fallback."""

    def __init__(self, force_fallback: bool = False) -> None:
        self._enc = None
        self.method = "char_div_4_fallback"
        if not force_fallback:
            try:
                import tiktoken

                self._enc = tiktoken.get_encoding("cl100k_base")
                self.method = "tiktoken:cl100k_base"
            except Exception:
                self._enc = None
                self.method = "char_div_4_fallback"

    def count(self, text: str | None) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return max(1, round(len(text) / 4))


@dataclass(slots=True)
class NormalizedToolCall:
    call_id: str | None
    tool_name: str
    signature_hash: str
    est_tokens: int


@dataclass(slots=True)
class UnifiedMessage:
    role: str
    content_est_tokens: int
    reasoning_est_tokens: int
    tool_calls: list[NormalizedToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    model: str | None = None
    is_synthetic: bool = False
    is_tool_error: bool = False
    attachment_count: int = 0
    attachment_bytes: int = 0


@dataclass(slots=True)
class UnifiedTrace:
    trace_id: str
    harness: str
    model: str
    outcome: str
    batch_cluster_hash: str | None
    batch_cluster_size: int
    messages: list[UnifiedMessage]
    published: int | None = None


_ERROR_PATTERNS = [
    re.compile(r"exit(?:ed with)? (?:code|status)[:\s]+[1-9]\d*", re.IGNORECASE),
    re.compile(r"command exited with [1-9]\d*", re.IGNORECASE),
    re.compile(r"return code[:\s]+[1-9]\d*", re.IGNORECASE),
    re.compile(r"process exited with code [1-9]\d*", re.IGNORECASE),
    re.compile(r"traceback \(most recent call last\):", re.IGNORECASE),
    re.compile(r"^\s*at .+\(.+:\d+:\d+\)", re.MULTILINE),
    re.compile(r"^panic: ", re.MULTILINE),
    re.compile(r"thread '.*' panicked at"),
    re.compile(r"goroutine \d+ \[running\]:"),
    re.compile(r"\bENOENT\b|\bEACCES\b|\bEPERM\b"),
    re.compile(r"permission denied", re.IGNORECASE),
    re.compile(r"\b(?:SyntaxError|TypeError|ReferenceError|ModuleNotFoundError|ImportError|AssertionError)\b"),
    re.compile(r"command not found", re.IGNORECASE),
    re.compile(r"no such file or directory", re.IGNORECASE),
    re.compile(r"^fatal: ", re.MULTILINE),
    re.compile(r"error\[E\d+\]:"),
    re.compile(r"segmentation fault", re.IGNORECASE),
    re.compile(r"<tool_use_error>|tool_use_error", re.IGNORECASE),
]


def detect_tool_error(text: str | None) -> bool:
    """Return True if a tool result string contains a recognized error signature."""
    if not text:
        return False
    # Check up to first 12k chars and last 4k chars so huge outputs stay fast.
    sample = text if len(text) <= 16_000 else (text[:12_000] + "\n" + text[-4_000:])
    return any(pat.search(sample) for pat in _ERROR_PATTERNS)


def parse_trace_bytes(
    raw_bytes: bytes,
    estimator: TokenEstimator,
    index_row: dict[str, Any] | None = None,
    batch_cluster_hash: str | None = None,
    batch_cluster_size: int = 1,
) -> UnifiedTrace:
    """Parse one trace file (plain or gzipped JSONL) into a UnifiedTrace."""
    plain = decode_maybe_gzip(raw_bytes)
    lines = plain.decode("utf-8", errors="replace").splitlines()

    session_header: dict[str, Any] = {}
    messages: list[UnifiedMessage] = []
    first_non_synthetic_model: str | None = None

    for raw_line in lines:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError:
            continue

        row_type = obj.get("type")
        if row_type == "session":
            session_header = obj
            continue
        if row_type != "message":
            continue

        msg = obj.get("message") or {}
        role = str(msg.get("role") or "unknown").strip().lower()
        content = msg.get("content")
        content_str = content if isinstance(content, str) else (json.dumps(content) if content is not None else "")

        reasoning = msg.get("reasoningContent")
        reasoning_str = reasoning if isinstance(reasoning, str) else ""

        raw_msg_model = msg.get("model")
        norm_msg_model = normalize_model(raw_msg_model) if raw_msg_model is not None else None
        is_synthetic = norm_msg_model == "<synthetic>"
        if role == "assistant" and norm_msg_model and norm_msg_model not in ("unknown", "<synthetic>"):
            if first_non_synthetic_model is None:
                first_non_synthetic_model = norm_msg_model

        parsed_tool_calls: list[NormalizedToolCall] = []
        raw_tool_calls = msg.get("toolCalls")
        if isinstance(raw_tool_calls, list):
            for tc in raw_tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or tc.get("name") or "unknown").strip().lower()
                t_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments", "")
                args_str = t_args if isinstance(t_args, str) else json.dumps(t_args, sort_keys=True)
                call_id = str(tc.get("id")) if tc.get("id") is not None else None
                parsed_tool_calls.append(
                    NormalizedToolCall(
                        call_id=call_id,
                        tool_name=t_name,
                        signature_hash=canonical_tool_call_hash(t_name, t_args),
                        est_tokens=estimator.count(t_name) + estimator.count(args_str),
                    )
                )

        attachments = msg.get("attachments")
        att_count = 0
        att_bytes = 0
        if isinstance(attachments, list):
            att_count = len(attachments)
            for att in attachments:
                if isinstance(att, dict):
                    data = att.get("data")
                    if isinstance(data, str):
                        att_bytes += len(data.encode("utf-8", errors="ignore"))

        tool_call_id = str(msg.get("toolCallId")) if msg.get("toolCallId") is not None else None
        is_tool_error = detect_tool_error(content_str) if role == "tool" else False

        messages.append(
            UnifiedMessage(
                role=role,
                content_est_tokens=estimator.count(content_str),
                reasoning_est_tokens=estimator.count(reasoning_str),
                tool_calls=parsed_tool_calls,
                tool_call_id=tool_call_id,
                model=norm_msg_model,
                is_synthetic=is_synthetic,
                is_tool_error=is_tool_error,
                attachment_count=att_count,
                attachment_bytes=att_bytes,
            )
        )

    idx = index_row or {}
    trace_id = str(idx.get("id") or session_header.get("id") or "unknown").strip()
    harness = str(idx.get("harness") or session_header.get("harness") or "unknown").strip().lower() or "unknown"
    raw_model = session_header.get("model") or idx.get("model") or first_non_synthetic_model
    model = normalize_session_model(raw_model)
    outcome = str(idx.get("outcome") or "unknown").strip().lower() or "unknown"
    published = idx.get("published")
    published_int = int(published) if isinstance(published, (int, float)) else None

    return UnifiedTrace(
        trace_id=trace_id,
        harness=harness,
        model=model,
        outcome=outcome,
        batch_cluster_hash=batch_cluster_hash,
        batch_cluster_size=max(1, batch_cluster_size),
        messages=messages,
        published=published_int,
    )


def load_index(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Load index.jsonl (or index.jsonl.gz) from data_dir."""
    data_dir = Path(data_dir)
    plain_path = data_dir / "index.jsonl"
    gz_path = data_dir / "index.jsonl.gz"
    if plain_path.exists():
        raw = plain_path.read_bytes()
    elif gz_path.exists():
        raw = decode_maybe_gzip(gz_path.read_bytes())
    else:
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        tid = str(obj.get("id", "")).strip()
        if tid:
            rows[tid] = obj
    return rows


def load_corpus(
    data_dir: Path,
    estimator: TokenEstimator | None = None,
) -> tuple[list[UnifiedTrace], dict[str, Any], TokenEstimator]:
    """Load all synced traces from data_dir with batch-cluster annotations."""
    data_dir = Path(data_dir)
    est = estimator or TokenEstimator()
    index_rows = load_index(data_dir)

    sync_meta: dict[str, Any] = {}
    meta_path = data_dir / "sync_meta.json"
    if meta_path.exists():
        sync_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Compute 5-word title prefix hashes across the corpus without keeping plaintext titles.
    trace_prefix_hashes: dict[str, str | None] = {}
    prefix_counts: Counter[str] = Counter()
    for tid, row in index_rows.items():
        h = title_prefix_hash(row.get("title"))
        trace_prefix_hashes[tid] = h
        if h is not None:
            prefix_counts[h] += 1

    traces_dir = data_dir / "traces"
    trace_files: dict[str, Path] = {}
    if traces_dir.exists():
        for p in sorted(traces_dir.iterdir()):
            if not p.is_file():
                continue
            if p.name.endswith(".jsonl.gz"):
                tid = p.name[: -len(".jsonl.gz")]
            elif p.name.endswith(".jsonl"):
                tid = p.name[: -len(".jsonl")]
            else:
                continue
            trace_files[tid] = p

    # If index exists, only analyze traces present in index (honoring takedowns).
    ordered_ids = sorted(index_rows.keys()) if index_rows else sorted(trace_files.keys())

    traces: list[UnifiedTrace] = []
    for tid in ordered_ids:
        path = trace_files.get(tid)
        if path is None:
            continue
        p_hash = trace_prefix_hashes.get(tid)
        cluster_size = prefix_counts[p_hash] if p_hash is not None else 1
        trace = parse_trace_bytes(
            raw_bytes=path.read_bytes(),
            estimator=est,
            index_row=index_rows.get(tid),
            batch_cluster_hash=p_hash if cluster_size >= 5 else None,
            batch_cluster_size=cluster_size,
        )
        traces.append(trace)

    return traces, sync_meta, est
