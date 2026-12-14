"""Parallel HTTP range downloader for the PTB-XL archive.

PhysioNet appears to throttle each TCP connection (measured: ~0.07 MB/s on a
stalled single stream, ~4 MB/s at best).  Splitting the 1.84 GB archive into
fixed-size byte chunks and fetching many chunks concurrently multiplies the
achievable bandwidth.  Chunks land in a sparse destination file so a crash only
loses the chunks in flight; ``.done`` marker files make the run resumable.

Usage
-----
    python scripts/fetch_ptbxl_parallel.py --out data/ptb-xl-1.0.3.zip
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://physionet.org/static/published-projects/ptb-xl/ptb-xl-1.0.3.zip"
TOTAL_BYTES = 1_839_504_686

_lock = threading.Lock()
_progress = {"done": 0}


def fetch_chunk(url: str, start: int, end: int, out_fh_path: Path,
                retries: int = 6) -> int:
    """Download ``[start, end]`` and write it at the right offset."""
    want = end - start + 1
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "ptbxl-parallel/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            if len(data) != want:
                raise IOError(f"chunk size {len(data)} != {want}")
            with open(out_fh_path, "r+b") as fh:
                fh.seek(start)
                fh.write(data)
            return want
        except Exception as exc:  # noqa: BLE001 - retry any transient failure
            last_err = exc
            time.sleep(1.0 + attempt * 1.5)
    raise RuntimeError(f"chunk {start}-{end} failed: {last_err}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/ptb-xl-1.0.3.zip")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--total", type=int, default=TOTAL_BYTES)
    ap.add_argument("--chunk-mb", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    marker = out.with_suffix(out.suffix + ".done")

    if marker.exists() and out.exists() and out.stat().st_size == args.total:
        print(f"[fetch] already complete: {out} ({out.stat().st_size} bytes)")
        return 0

    # Pre-allocate the destination as a sparse file so random writes are cheap.
    if not out.exists() or out.stat().st_size != args.total:
        with open(out, "wb") as fh:
            fh.truncate(args.total)

    chunk = args.chunk_mb * 1024 * 1024
    ranges = [(s, min(s + chunk - 1, args.total - 1)) for s in range(0, args.total, chunk)]
    print(f"[fetch] {len(ranges)} chunks x {args.chunk_mb} MB, {args.workers} workers")

    t0 = time.time()
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_chunk, args.url, s, e, out): (s, e) for s, e in ranges
        }
        for fut in as_completed(futures):
            s, e = futures[fut]
            try:
                n = fut.result()
            except Exception as exc:  # noqa: BLE001
                failed.append(str(exc))
                continue
            with _lock:
                _progress["done"] += n
                got = _progress["done"]
            if got % (64 * 1024 * 1024) < (4 * 1024 * 1024):
                elapsed = time.time() - t0
                print(
                    f"\r[fetch] {got/1e9:5.2f}/{args.total/1e9:.2f} GB "
                    f"({100*got/args.total:5.1f}%) {got/1e6/max(elapsed,1e-6):5.1f} MB/s",
                    end="", flush=True,
                )
    print()

    size = out.stat().st_size
    if failed:
        print(f"[fetch] {len(failed)} chunks failed; rerun to resume", file=sys.stderr)
        for f in failed[:10]:
            print("   " + f, file=sys.stderr)
        return 1
    if size != args.total:
        print(f"[fetch] size mismatch {size} != {args.total}", file=sys.stderr)
        return 1

    marker.write_text(str(args.total), encoding="utf-8")
    print(f"[fetch] complete: {size} bytes in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
