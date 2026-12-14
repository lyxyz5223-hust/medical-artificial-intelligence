"""Download and unpack the official PTB-XL v1.0.3 archive from PhysioNet.

PhysioNet publishes the whole dataset as a single 1.8 GB zip, which downloads far
faster than 87k individual ``.hea``/``.dat`` requests.  This script fetches the
zip with HTTP range resumption, verifies its size, then extracts only
``records100/`` plus the metadata files (the 500 Hz ``records500/`` tree is not
needed for this coursework).

Usage
-----
    python scripts/download_data.py --out data/ptb_xl_1.0.3
    python scripts/download_data.py --out data/ptb_xl_1.0.3 --keep-zip
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ZIP_URL = "https://physionet.org/static/published-projects/ptb-xl/ptb-xl-1.0.3.zip"
ZIP_BYTES = 1_839_504_686
# Only the 100 Hz tree and the metadata tables are required by the coursework.
WANTED_PREFIXES = ("records100/",)
WANTED_FILES = {
    "ptbxl_database.csv",
    "scp_statements.csv",
    "LICENSE.txt",
    "RECORDS",
    "example_physionet.py",
    "ptbxl_v102_changelog.txt",
    "ptbxl_v103_changelog.txt",
}


def download_with_resume(url: str, dest: Path, expected: int | None = None) -> Path:
    """Stream ``url`` into ``dest``, resuming a partial ``.part`` file when present."""
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if expected and have == expected:
        os.replace(part, dest)
        print(f"[download] already complete ({have/1e9:.2f} GB)")
        return dest

    total = expected or 0
    for attempt in range(6):
        have = part.stat().st_size if part.exists() else 0
        if total and have >= total:
            break
        headers = {"User-Agent": "ptbxl-downloader/1.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status == 200 and have:
                    # Server ignored Range; restart cleanly.
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                if not total:
                    cd = resp.headers.get("Content-Length")
                    total = int(cd) + have if cd else 0
                t0 = time.time()
                with open(part, mode) as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        have += len(chunk)
                        if total and have % (64 << 20) < (1 << 20):
                            pct = 100 * have / total
                            mbps = have / 1e6 / max(time.time() - t0, 1e-6)
                            print(
                                f"\r[download] {have/1e9:5.2f}/{total/1e9:.2f} GB "
                                f"({pct:5.1f}%) {mbps:5.1f} MB/s",
                                end="",
                                flush=True,
                            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"\n[download] interrupted ({exc}); retrying segment {attempt+1}")
            time.sleep(3.0 * (attempt + 1))
            continue
        print()
        if not total or have >= total:
            break

    final = part.stat().st_size if part.exists() else 0
    if total and final != total:
        raise RuntimeError(f"incomplete download: {final} of {total} bytes")
    os.replace(part, dest)
    return dest


def extract(zip_path: Path, out: Path, keep_zip: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        # Archive root may be ``ptb-xl-1.0.3/`` or flat; normalise by stripping it.
        root = ""
        if names and names[0].startswith("ptb-xl-1.0.3/"):
            root = "ptb-xl-1.0.3/"

        targets = []
        for name in names:
            rel = name[len(root):] if root and name.startswith(root) else name
            if not rel or rel.endswith("/"):
                continue
            if rel.startswith(WANTED_PREFIXES) or rel in WANTED_FILES:
                targets.append((name, rel))

        print(f"[extract] {len(targets)} entries -> {out}")
        for i, (src, rel) in enumerate(targets, 1):
            dest = out / rel
            if dest.exists() and dest.stat().st_size == zf.getinfo(src).file_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(src) as rf, open(dest, "wb") as wf:
                while True:
                    chunk = rf.read(1 << 20)
                    if not chunk:
                        break
                    wf.write(chunk)
            if i % 20000 == 0:
                print(f"          {i}/{len(targets)}")

    if not keep_zip:
        zip_path.unlink(missing_ok=True)
        print("[extract] removed archive to save disk space")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/ptb_xl_1.0.3", help="destination directory")
    ap.add_argument("--keep-zip", action="store_true", help="keep the downloaded archive")
    ap.add_argument("--zip", default="data/ptb-xl-1.0.3.zip", help="archive cache path")
    ap.add_argument("--url", default=ZIP_URL)
    ap.add_argument("--no-download", action="store_true", help="extract an existing archive")
    args = ap.parse_args()

    out = Path(args.out)
    zip_path = Path(args.zip)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_download:
        print(f"[download] {args.url}")
        download_with_resume(args.url, zip_path, ZIP_BYTES)

    extract(zip_path, out, args.keep_zip)

    db = out / "ptbxl_database.csv"
    n_dat = sum(1 for _ in (out / "records100").rglob("*.dat"))
    print(f"[verify] ptbxl_database.csv exists: {db.exists()}")
    print(f"[verify] records100 .dat files: {n_dat}")
    if not db.exists() or n_dat < 21700:
        print("WARNING: dataset incomplete", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
