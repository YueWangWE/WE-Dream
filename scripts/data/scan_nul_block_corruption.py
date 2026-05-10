#!/usr/bin/env python3
"""Scan files for BeeGFS partial-flush corruption: 512 KiB runs of NUL bytes.

The corruption fingerprint is a contiguous block of NUL bytes whose length
is a multiple of 524288 bytes (= 512 KiB = the BeeGFS storage block size).
Real parquet / mp4 / jsonl files essentially never contain a NUL run that
long, so any hit is almost certainly corrupted data.

Usage:
    python scan_nul_block_corruption.py <root_dir> [--ext .parquet,.mp4] [-j 16]

Example:
    python scripts/data/scan_nul_block_corruption.py \\
        /mnt/beegfs/datasets/wam_data/dreamzero-egodex-pretrain \\
        --ext .parquet,.mp4 -j 16

Output: one line per BAD file ("BAD <path> max_run=<N> first_off=<N>"),
plus a final summary. Exits 0 if no corruption, 1 if any found.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BLOCK = 524288  # 512 KiB
READ_CHUNK = 8 * 1024 * 1024  # 8 MiB
NEEDLE = bytes(BLOCK)         # 512 KiB of zeros


def scan_one(path_str: str) -> tuple[str, int, int, int, str | None]:
    """Return (path, size, max_consecutive_NUL_bytes, first_offset, error)."""
    try:
        size = os.path.getsize(path_str)
    except OSError as e:
        return (path_str, -1, -1, -1, repr(e))
    max_run = 0
    first_off = -1
    pos = 0
    overlap = b""
    try:
        with open(path_str, "rb") as f:
            while True:
                chunk = f.read(READ_CHUNK)
                if not chunk:
                    break
                # Concatenate overlap so a NUL run straddling chunks is found.
                window = overlap + chunk
                # Quick test: any 512 KiB NUL block at all?
                idx = window.find(NEEDLE)
                if idx >= 0 and first_off < 0:
                    first_off = pos - len(overlap) + idx
                # Track max run length explicitly (more informative than just yes/no).
                run = 0
                for byte in window:  # slow if pure-Python, but only entered for big files
                    if byte == 0:
                        run += 1
                        if run > max_run:
                            max_run = run
                    else:
                        run = 0
                # Keep the last (BLOCK-1) bytes for the next iter as overlap.
                overlap = window[-(BLOCK - 1):]
                pos += len(chunk)
    except Exception as e:
        return (path_str, size, max_run, first_off, repr(e))
    return (path_str, size, max_run, first_off, None)


def fast_scan_one(path_str: str) -> tuple[str, int, int, int, str | None]:
    """Faster variant: only checks for *presence* of a 512 KiB NUL block.

    Streams the file in 8 MiB chunks; uses a (BLOCK-1)-byte overlap so a NUL
    block straddling chunk boundaries is still detected. Avoids the per-byte
    Python loop in scan_one(); reports max_run = -1 (not computed).
    """
    try:
        size = os.path.getsize(path_str)
    except OSError as e:
        return (path_str, -1, -2, -1, repr(e))
    pos = 0
    overlap = b""
    try:
        with open(path_str, "rb") as f:
            while True:
                chunk = f.read(READ_CHUNK)
                if not chunk:
                    break
                window = overlap + chunk
                idx = window.find(NEEDLE)
                if idx >= 0:
                    first_off = pos - len(overlap) + idx
                    return (path_str, size, BLOCK, first_off, None)
                overlap = window[-(BLOCK - 1):] if len(window) >= BLOCK else window
                pos += len(chunk)
    except Exception as e:
        return (path_str, size, -2, -1, repr(e))
    return (path_str, size, 0, -1, None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="directory to scan")
    p.add_argument("--ext", default=".parquet,.mp4",
                   help="comma-separated extensions to scan (default: .parquet,.mp4)")
    p.add_argument("-j", "--jobs", type=int, default=16,
                   help="parallel scan workers (default: 16)")
    p.add_argument("--slow", action="store_true",
                   help="also compute max NUL-run length (slower, more diagnostic)")
    p.add_argument("--limit", type=int, default=0,
                   help="stop after N bad files (0 = no limit)")
    args = p.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        sys.exit(f"ERROR: {root} not a directory")

    exts = [e if e.startswith(".") else "." + e for e in args.ext.split(",") if e]
    files: list[str] = []
    for ext in exts:
        files.extend(str(p) for p in root.rglob(f"*{ext}"))
    files.sort()
    print(f"[scan] root={root}  exts={exts}  files={len(files)}  jobs={args.jobs}",
          flush=True)
    if not files:
        return

    fn = scan_one if args.slow else fast_scan_one
    bad: list[tuple] = []
    errors: list[tuple] = []
    progress_every = max(1, len(files) // 50)
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as exe:
        for path, size, max_run, first_off, err in exe.map(fn, files, chunksize=4):
            done += 1
            if err:
                errors.append((path, err))
                print(f"ERR {path}  size={size}  err={err}", flush=True)
            elif max_run >= BLOCK or first_off >= 0:
                bad.append((path, size, max_run, first_off))
                print(f"BAD {path}  size={size}  max_run={max_run}  first_off={first_off}",
                      flush=True)
                if args.limit and len(bad) >= args.limit:
                    print(f"[scan] hit --limit={args.limit}, stopping early", flush=True)
                    break
            if done % progress_every == 0:
                print(f"[scan] {done}/{len(files)}  bad={len(bad)}  err={len(errors)}",
                      file=sys.stderr, flush=True)

    print()
    print("=" * 64)
    print(f"[summary] scanned={done}/{len(files)}  bad={len(bad)}  errors={len(errors)}")
    if bad:
        print("[summary] first 10 bad files:")
        for path, size, max_run, first_off in bad[:10]:
            print(f"  {path}  (size={size}, first NUL block at offset {first_off})")
    if errors:
        print(f"[summary] errors during scan ({len(errors)}):")
        for path, err in errors[:10]:
            print(f"  {path}: {err}")
    sys.exit(1 if (bad or errors) else 0)


if __name__ == "__main__":
    main()
