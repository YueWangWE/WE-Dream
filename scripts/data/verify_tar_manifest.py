#!/usr/bin/env python3
"""Checksum tar-packed dataset shards against a MANIFEST.sha256.

The dreamzero pretrain repos ship data as `data/chunk-NNN.tar`, while the
manifest lists the *members* inside those tars as `data/chunk-NNN/episode.parquet`
in a three-column `<sha256> <size> <path>` format that `sha256sum -c` cannot read.
This streams each tar once, hashing members in place, so nothing is extracted.

Usage:
  python verify_tar_manifest.py <dataset_dir> [--jobs N] [--manifest NAME]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

CHUNK = 1 << 20


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("dataset_dir")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--manifest", default="MANIFEST.sha256")
    p.add_argument("--subdir", default="data")
    return p.parse_args()


def hash_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with path.open("rb") as fh:
        while True:
            buf = fh.read(CHUNK)
            if not buf:
                break
            h.update(buf)
            n += len(buf)
    return h.hexdigest(), n


def load_manifest(path: Path) -> dict[str, tuple[str, int]]:
    expected: dict[str, tuple[str, int]] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 3:
                continue
            digest, size, rel = parts
            expected[rel] = (digest, int(size))
    return expected


def hash_tar(tar_path: str, prefix: str) -> tuple[str, dict[str, tuple[str, int]], str]:
    """Return {manifest_path: (sha256, size)} for every regular member."""
    found: dict[str, tuple[str, int]] = {}
    try:
        # Stream mode: never seeks, so a truncated tar raises instead of silently
        # returning a short member list.
        with tarfile.open(tar_path, "r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                h = hashlib.sha256()
                n = 0
                while True:
                    buf = fh.read(CHUNK)
                    if not buf:
                        break
                    h.update(buf)
                    n += len(buf)
                found[f"{prefix}/{member.name}"] = (h.hexdigest(), n)
    except Exception as e:  # noqa: BLE001 - report, don't abort the whole run
        return tar_path, found, f"{type(e).__name__}: {e}"
    return tar_path, found, ""


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_dir)
    manifest = load_manifest(root / args.manifest)
    print(f"manifest entries : {len(manifest)}")

    tars = sorted((root / args.subdir).glob("*.tar"))
    print(f"tar shards       : {len(tars)}")

    bad_tars: list[str] = []
    seen: dict[str, tuple[str, int]] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(hash_tar, str(t), args.subdir) for t in tars]
        for fut in as_completed(futs):
            tar_path, found, err = fut.result()
            done += 1
            if err:
                bad_tars.append(f"{Path(tar_path).name}: {err}")
            seen.update(found)
            if done % 25 == 0 or done == len(tars):
                print(f"  {done}/{len(tars)} shards hashed", flush=True)

    extra = [p for p in seen if p not in manifest]
    corrupt = [
        p
        for p, (d, s) in seen.items()
        if p in manifest and (manifest[p][0] != d or manifest[p][1] != s)
    ]

    # Not every manifest entry lives in a tar: the `meta/*` files ship loose
    # alongside the shards. Hash those off disk rather than calling them missing.
    missing: list[str] = []
    loose = 0
    for p in (p for p in manifest if p not in seen):
        f = root / p
        if not f.is_file():
            missing.append(p)
            continue
        if hash_file(f) != manifest[p]:
            corrupt.append(p)
        else:
            loose += 1

    print(f"members hashed   : {len(seen)}")
    print(f"loose files ok   : {loose}")
    print(f"unreadable tars  : {len(bad_tars)}")
    print(f"missing members  : {len(missing)}")
    print(f"checksum bad     : {len(corrupt)}")
    print(f"not in manifest  : {len(extra)}")
    for x in (bad_tars + missing[:10] + corrupt[:10] + extra[:10])[:30]:
        print(f"  ! {x}")

    sys.exit(1 if (bad_tars or missing or corrupt) else 0)


if __name__ == "__main__":
    main()
