#!/usr/bin/env python3
"""Rewrite the absolute paths inside a v25 mp4 index after moving the data.

Step 2 records ``mp4_path`` as an absolute path, and Step 3 (LAM) and Step 4
(LeRobot) open exactly that string. Restore the mp4 tree under a different
mount and every episode fails to open, so the index has to be rebased before
anything downstream runs.

Typical use after pulling the backup onto a new machine:

    python scripts/data/rebase_worldengine_v25_index.py \\
        --index data/worldengine_v25/index/mp4_index.jsonl \\
        --old /mnt/cachefs/boqianli/projects/psi-brain \\
        --new /new/mount/psi-brain

Idempotent: rows already pointing at ``--new`` are left alone, so re-running is
harmless. Nothing is written unless the sampled rewritten paths actually exist
on disk, which catches a wrong ``--new`` before it corrupts the index.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

PATH_KEYS = ("mp4_path", "mcap_path")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True, help="mp4_index.jsonl to rebase")
    p.add_argument("--old", required=True, help="path prefix as recorded")
    p.add_argument("--new", required=True, help="path prefix to write instead")
    p.add_argument("--output", default=None,
                   help="write here instead of replacing --index in place")
    p.add_argument("--check_samples", type=int, default=200,
                   help="rewritten mp4 paths to stat before committing (0 skips)")
    p.add_argument("--keys", default=",".join(PATH_KEYS),
                   help="comma-separated fields to rewrite")
    args = p.parse_args()

    src = Path(args.index)
    if not src.is_file():
        print(f"ERROR: no such index: {src}", file=sys.stderr)
        return 1
    old = args.old.rstrip("/")
    new = args.new.rstrip("/")
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]

    rows: list[dict] = []
    n_hit = 0
    n_already = 0
    with src.open(encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"ERROR: {src}:{ln}: {e}", file=sys.stderr)
                return 1
            touched = False
            for k in keys:
                v = rec.get(k)
                if not isinstance(v, str) or not v:
                    continue
                if v.startswith(old + "/"):
                    rec[k] = new + v[len(old):]
                    touched = True
                elif v.startswith(new + "/"):
                    n_already += 1
            if touched:
                n_hit += 1
            rows.append(rec)

    print(f"[read] {len(rows):,} rows · {n_hit:,} rewritten · "
          f"{n_already:,} already pointed at --new")
    if n_hit == 0:
        print("Nothing matched --old. Check the prefix; index left untouched.")
        return 0 if n_already else 1

    # A wrong --new would silently produce an index of dead paths, so prove a
    # sample resolves before overwriting anything.
    if args.check_samples > 0:
        cands = [r["mp4_path"] for r in rows
                 if isinstance(r.get("mp4_path"), str)
                 and r["mp4_path"].startswith(new + "/")]
        sample = random.sample(cands, min(args.check_samples, len(cands))) if cands else []
        missing = [q for q in sample if not os.path.isfile(q)]
        print(f"[check] {len(sample)} sampled rewritten mp4 paths · "
              f"{len(sample) - len(missing)} exist · {len(missing)} missing")
        if missing:
            print("ERROR: rewritten paths do not exist -- is --new correct?",
                  file=sys.stderr)
            for q in missing[:5]:
                print(f"  {q}", file=sys.stderr)
            print("Index NOT modified.", file=sys.stderr)
            return 1

    dst = Path(args.output) if args.output else src
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(dst)
    print(f"[write] {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
