"""Sync public CC0 traces from commontraces.org and honor upstream removals."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import gzip
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

DEFAULT_INDEX_URL = "https://files.commontraces.org/exports/index.jsonl.gz"
GZIP_MAGIC = b"\x1f\x8b"
USER_AGENT = "commons-waste/0.1.0 (+https://nevolin.be)"

Fetcher = Callable[[str, float], bytes]


def is_gzip_bytes(raw: bytes) -> bool:
    """Return True if raw bytes begin with the gzip magic header (1f 8b)."""
    return len(raw) >= 2 and raw[:2] == GZIP_MAGIC


def decode_maybe_gzip(raw: bytes) -> bytes:
    """Decompress gzip bytes when 1f 8b magic header is present; else return raw."""
    if is_gzip_bytes(raw):
        return gzip.decompress(raw)
    return raw


def default_fetch(url: str, timeout: float = 30.0) -> bytes:
    """Fetch URL bytes with a clean User-Agent and basic retry for transient errors."""
    last_err: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, path)


def _trace_id_from_filename(filename: str) -> str | None:
    if filename.endswith(".jsonl.gz"):
        return filename[: -len(".jsonl.gz")]
    if filename.endswith(".jsonl"):
        return filename[: -len(".jsonl")]
    return None


def parse_index_bytes(index_jsonl_bytes: bytes) -> dict[str, dict]:
    """Parse plain JSONL index bytes into a trace_id -> metadata dict."""
    rows: dict[str, dict] = {}
    for line in index_jsonl_bytes.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        trace_id = str(obj.get("id", "")).strip()
        if trace_id:
            rows[trace_id] = obj
    return rows


def sync_corpus(
    out_dir: Path,
    index_url: str = DEFAULT_INDEX_URL,
    timeout: float = 30.0,
    max_workers: int = 8,
    fetcher: Fetcher | None = None,
) -> dict:
    """Sync index.jsonl.gz and trace files into out_dir, deleting removed trace IDs."""
    fetch = fetcher or default_fetch
    out_dir = Path(out_dir)
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    raw_index = fetch(index_url, timeout)
    plain_index = decode_maybe_gzip(raw_index)
    index_sha256 = hashlib.sha256(plain_index).hexdigest()

    _atomic_write_bytes(out_dir / "index.jsonl", plain_index)
    gz_index = raw_index if is_gzip_bytes(raw_index) else gzip.compress(plain_index)
    _atomic_write_bytes(out_dir / "index.jsonl.gz", gz_index)

    index_rows = parse_index_bytes(plain_index)
    valid_ids = set(index_rows.keys())

    # Honor upstream privacy takedowns: delete any local trace not in the latest index.
    removed_count = 0
    for existing in list(traces_dir.iterdir()):
        if not existing.is_file():
            continue
        tid = _trace_id_from_filename(existing.name)
        if tid is not None and tid not in valid_ids:
            existing.unlink(missing_ok=True)
            removed_count += 1

    to_download: list[tuple[str, str]] = []
    skipped_existing = 0
    for trace_id, row in index_rows.items():
        target = traces_dir / f"{trace_id}.jsonl.gz"
        if target.exists() and target.stat().st_size > 0:
            skipped_existing += 1
            continue
        file_url = str(row.get("file", "")).strip()
        if file_url:
            to_download.append((trace_id, file_url))

    downloaded = 0
    failed = 0

    def _download_one(item: tuple[str, str]) -> bool:
        trace_id, file_url = item
        try:
            body = fetch(file_url, timeout)
            if not body:
                return False
            # Store consistently as valid gzip even if HTTP middleware decompressed it.
            payload = body if is_gzip_bytes(body) else gzip.compress(body)
            _atomic_write_bytes(traces_dir / f"{trace_id}.jsonl.gz", payload)
            return True
        except Exception:
            return False

    if to_download:
        workers = max(1, min(max_workers, len(to_download)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for ok in pool.map(_download_one, to_download):
                if ok:
                    downloaded += 1
                else:
                    failed += 1

    snapshot_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = {
        "snapshot_utc": snapshot_utc,
        "index_url": index_url,
        "trace_count": len(index_rows),
        "downloaded_count": downloaded,
        "skipped_existing_count": skipped_existing,
        "removed_count": removed_count,
        "failed_count": failed,
        "index_sha256": index_sha256,
    }
    _atomic_write_bytes(
        out_dir / "sync_meta.json",
        (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return meta
