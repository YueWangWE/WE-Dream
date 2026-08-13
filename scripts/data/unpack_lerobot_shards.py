#!/usr/bin/env python3
"""Unpack `data/chunk-NNN.tar` / `videos/chunk-NNN.tar` shards in place.

Datasets published on ModelScope ship each chunk as a tar whose members are
already prefixed with `chunk-NNN/`, so extracting into the parent directory
reproduces the LeRobot layout the dataloader expects. Each shard is verified
member-by-member (presence + size) before its tar is optionally removed, so a
partial extraction can never be mistaken for a finished one.

Usage:
  python unpack_lerobot_shards.py <dataset_root> [--subdirs data videos]
                                  [--jobs N] [--delete-tars] [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("--subdirs", nargs="+", default=["data", "videos"])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--delete-tars", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def unpack(tar_path_s: str, delete: bool) -> tuple[str, int, int, str]:
    """Extract one shard, then verify every member landed at the right size."""
    tar_path = Path(tar_path_s)
    dest = tar_path.parent
    members = 0
    bytes_out = 0
    try:
        expected: list[tuple[str, int]] = []
        # Random-access mode so extractall can seek; the archive was already
        # integrity-checked upstream.
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(dest, filter="data")
            for m in tf.getmembers():
                if m.isfile():
                    expected.append((m.name, m.size))

        for name, size in expected:
            p = dest / name
            if not p.is_file():
                return tar_path_s, members, bytes_out, f"missing after extract: {name}"
            actual = p.stat().st_size
            if actual != size:
                return (
                    tar_path_s,
                    members,
                    bytes_out,
                    f"size differs for {name}: {actual} != {size}",
                )
            members += 1
            bytes_out += size

        if delete:
            tar_path.unlink()
    except Exception as e:  # noqa: BLE001
        return tar_path_s, members, bytes_out, f"{type(e).__name__}: {e}"
    return tar_path_s, members, bytes_out, ""


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root)

    tars: list[str] = []
    for sub in args.subdirs:
        d = root / sub
        if not d.is_dir():
            print(f"  (skip {sub}: not present)")
            continue
        found = sorted(str(p) for p in d.glob("chunk-*.tar"))
        print(f"  {sub}: {len(found)} tar shards")
        tars.extend(found)

    if not tars:
        print("nothing to unpack")
        return
    if args.dry_run:
        print(f"dry-run: would unpack {len(tars)} shards into place")
        return

    total_members = 0
    total_bytes = 0
    failures: list[str] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(unpack, t, args.delete_tars) for t in tars]
        for fut in as_completed(futs):
            tar_path, members, nbytes, err = fut.result()
            done += 1
            total_members += members
            total_bytes += nbytes
            if err:
                failures.append(f"{Path(tar_path).name}: {err}")
                print(f"  FAIL {Path(tar_path).name}: {err}", flush=True)
            if done % 10 == 0 or done == len(tars):
                print(
                    f"  {done}/{len(tars)} shards, {total_members} files, "
                    f"{total_bytes / 2**30:.1f} GiB",
                    flush=True,
                )

    print(f"\nfiles extracted: {total_members}")
    print(f"bytes extracted: {total_bytes / 2**30:.1f} GiB")
    print(f"failures       : {len(failures)}")
    for f in failures[:20]:
        print(f"  ! {f}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
