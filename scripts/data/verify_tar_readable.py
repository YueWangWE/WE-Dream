#!/usr/bin/env python3
"""Stream every tar shard end-to-end to prove it is not truncated or corrupt.

Byte-size checks against the hub only prove the right number of bytes landed.
This reads each shard in tar stream mode, which validates per-member headers and
raises on a short read, catching silent truncation that size checks miss.

Usage:
  python verify_tar_readable.py <dir> [<dir> ...] [--jobs N]
"""

from __future__ import annotations

import argparse
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

CHUNK = 1 << 22


def check_tar(path: str) -> tuple[str, int, int, str]:
    members = 0
    total = 0
    try:
        with tarfile.open(path, "r|") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                fh = tf.extractfile(m)
                if fh is None:
                    continue
                n = 0
                while True:
                    buf = fh.read(CHUNK)
                    if not buf:
                        break
                    n += len(buf)
                if n != m.size:
                    return path, members, total, f"short member {m.name}: {n}/{m.size}"
                members += 1
                total += n
    except Exception as e:  # noqa: BLE001
        return path, members, total, f"{type(e).__name__}: {e}"
    return path, members, total, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    failures: list[str] = []
    for d in args.dirs:
        root = Path(d)
        tars = sorted(str(p) for p in root.rglob("*.tar"))
        print(f"\n=== {root.name}: {len(tars)} shards ===", flush=True)
        members = total = done = 0
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(check_tar, t) for t in tars]
            for fut in as_completed(futs):
                path, m, b, err = fut.result()
                done += 1
                members += m
                total += b
                if err:
                    failures.append(f"{root.name}/{Path(path).name}: {err}")
                    print(f"  FAIL {Path(path).name}: {err}", flush=True)
                if done % 10 == 0 or done == len(tars):
                    print(
                        f"  {done}/{len(tars)} shards, "
                        f"{members} members, {total / 2**30:.1f} GiB read",
                        flush=True,
                    )
        print(f"  -> members={members}  bytes={total / 2**30:.1f} GiB")

    print(f"\nfailures: {len(failures)}")
    for f in failures:
        print(f"  ! {f}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
