"""Determine the true byte encoding of ptbxl_database.csv by byte inspection."""

from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

csv = Path("data/ptb_xl_1.0.3/ptbxl_database.csv")
raw = csv.read_bytes()
print("file size:", len(raw))

# Does the whole file validate as UTF-8?
try:
    text = raw.decode("utf-8")
    print("strict utf-8 decode: OK")
    utf8_ok = True
except UnicodeDecodeError as exc:
    print(f"strict utf-8 decode: FAIL at byte {exc.start}: {exc.reason}")
    utf8_ok = False

# Locate the ecg_id=172 row and dump its raw bytes around 'sv'.
key = b"ecg_id,patient_id"
lines = raw.split(b"\n")
hdr = lines[0]
print("header field count:", len(hdr.split(b",")))
report_idx = hdr.split(b",").index(b"report")
print("report column index:", report_idx)

target = None
for line in lines[1:]:
    if line.startswith(b"172,") and line.split(b",")[0] == b"172":
        target = line
        break
if target:
    field = target.split(b",")[report_idx]
    print("\nraw report bytes for ecg_id=172:")
    print(" ", field[:110])

    # Bytes high-bit census
    hi = sorted({b for b in field if b > 127})
    print("high bytes present:", [hex(b) for b in hi])

    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            print(f"  {enc:8s} -> {field.decode(enc)[:95]!r}")
        except UnicodeDecodeError as exc:
            print(f"  {enc:8s} -> FAIL {exc.reason} at {exc.start}")

# Sample a German row too, since German umlauts are the common case.
for line in lines[1:]:
    if b"\xc3\xa4" in line or b"\xe4" in line:
        f = line.split(b",")[report_idx]
        print("\nraw German-ish report bytes:")
        print(" ", f[:110])
        for enc in ("utf-8", "latin-1"):
            try:
                print(f"  {enc:8s} -> {f.decode(enc)[:95]!r}")
            except UnicodeDecodeError as exc:
                print(f"  {enc:8s} -> FAIL {exc.reason}")
        break

if utf8_ok:
    print("\nVERDICT: file is valid UTF-8; decode with encoding='utf-8'.")
else:
    print("\nVERDICT: file is NOT valid UTF-8; decode with encoding='latin-1'.")
