#!/usr/bin/env python3
"""Verify a staged tar tree faithfully captures the dataset it was packed from.

Written for datasets whose videos/ tree is symlinks into a corpus on another
filesystem: a plain tar stores the link instead of the frames, producing an
archive that looks fine here (the link target still resolves) yet unpacks to
dangling paths anywhere else. A size check against the hub cannot see this, and
a readability scan silently skips link members, so this compares each shard
against the source directory it came from:

  * member set matches the source chunk exactly (nothing missing or extra)
  * every member is a regular file -- no symlink or hardlink entries survive
  * member sizes equal the source sizes, resolved through the symlinks
  * sampled members are byte-identical to their source (sha256)

Usage:
  python verify_packaged_shards.py <dataset_root> <stage_dir>
                                   [--subdirs data videos] [--jobs N]
                                   [--sample-sha N]
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

READ_CHUNK = 1 << 22


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("stage_dir")
    ap.add_argument("--subdirs", nargs="+", default=["data", "videos"])
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument(
        "--sample-sha",
        type=int,
        default=2,
        help="Members per shard to compare byte-for-byte (0 disables).",
    )
    return ap.parse_args()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for buf in iter(lambda: fh.read(READ_CHUNK), b""):
            h.update(buf)
    return h.hexdigest()


def sha_stream(fh) -> str:
    h = hashlib.sha256()
    while True:
        buf = fh.read(READ_CHUNK)
        if not buf:
            break
        h.update(buf)
    return h.hexdigest()


def check_shard(task: tuple[str, str, str, int, int]) -> tuple[str, int, list[str]]:
    """Compare one tar against the source chunk directory it was built from."""
    tar_path_s, src_chunk_s, chunk, sample_n, seed = task
    tar_path = Path(tar_path_s)
    src_chunk = Path(src_chunk_s)
    problems: list[str] = []

    # Source truth: relative path -> size with symlinks resolved.
    src: dict[str, int] = {}
    for p in src_chunk.rglob("*"):
        if p.is_dir():
            continue
        rel = f"{chunk}/{p.relative_to(src_chunk).as_posix()}"
        try:
            src[rel] = p.stat().st_size  # follows symlinks
        except OSError as e:
            problems.append(f"source unreadable {rel}: {e}")
    if problems:
        return tar_path.name, 0, problems

    found: dict[str, int] = {}
    try:
        with tarfile.open(tar_path, "r") as tf:
            for m in tf.getmembers():
                if m.isdir():
                    continue
                if m.issym() or m.islnk():
                    kind = "symlink" if m.issym() else "hardlink"
                    problems.append(f"{kind} member (frames not captured): {m.name}")
                    continue
                if not m.isfile():
                    problems.append(f"non-regular member: {m.name}")
                    continue
                found[m.name] = m.size

            missing = sorted(set(src) - set(found))
            extra = sorted(set(found) - set(src))
            for x in missing[:5]:
                problems.append(f"missing from tar: {x}")
            if len(missing) > 5:
                problems.append(f"... {len(missing) - 5} more missing")
            for x in extra[:5]:
                problems.append(f"unexpected in tar: {x}")

            for name, size in found.items():
                want = src.get(name)
                if want is not None and want != size:
                    problems.append(f"size differs {name}: tar={size} src={want}")

            shared = sorted(set(src) & set(found))
            if sample_n and shared and not problems:
                rnd = random.Random(seed)
                for name in rnd.sample(shared, min(sample_n, len(shared))):
                    fh = tf.extractfile(name)
                    if fh is None:
                        problems.append(f"cannot extract {name}")
                        continue
                    got = sha_stream(fh)
                    want_sha = sha_file(src_chunk / name[len(chunk) + 1 :])
                    if got != want_sha:
                        problems.append(f"sha256 differs {name}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"{type(e).__name__}: {e}")

    return tar_path.name, len(found), problems


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root)
    stage = Path(args.stage_dir)

    tasks: list[tuple[str, str, str, int, int]] = []
    for i, sub in enumerate(args.subdirs):
        src_dir = root / sub
        stage_dir = stage / sub
        if not src_dir.is_dir():
            print(f"  (skip {sub}: absent in source)")
            continue
        chunks = sorted(p.name for p in src_dir.glob("chunk-*") if p.is_dir())
        for j, chunk in enumerate(chunks):
            tar_path = stage_dir / f"{chunk}.tar"
            if not tar_path.is_file():
                print(f"  MISSING SHARD {sub}/{chunk}.tar")
                tasks.append(("", "", chunk, 0, 0))
                continue
            tasks.append(
                (str(tar_path), str(src_dir / chunk), chunk, args.sample_sha, i * 1000 + j)
            )

    real = [t for t in tasks if t[0]]
    absent = len(tasks) - len(real)
    print(f"shards to verify: {len(real)}  (missing shards: {absent})")

    # meta is uploaded as-is; confirm it was copied verbatim.
    meta_problems: list[str] = []
    src_meta, stage_meta = root / "meta", stage / "meta"
    if src_meta.is_dir():
        for p in sorted(src_meta.iterdir()):
            if not p.is_file():
                continue
            q = stage_meta / p.name
            if not q.is_file():
                meta_problems.append(f"meta missing: {p.name}")
            elif q.stat().st_size != p.stat().st_size:
                meta_problems.append(f"meta size differs: {p.name}")
    print(f"meta files checked: {len(list(src_meta.iterdir())) if src_meta.is_dir() else 0}"
          f"  problems: {len(meta_problems)}")

    total_members = 0
    failures: list[str] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(check_shard, t) for t in real]
        for fut in as_completed(futs):
            name, members, problems = fut.result()
            done += 1
            total_members += members
            for p in problems:
                failures.append(f"{name}: {p}")
                print(f"  FAIL {name}: {p}", flush=True)
            if done % 20 == 0 or done == len(real):
                print(f"  {done}/{len(real)} shards, {total_members} members", flush=True)

    print(f"\nmembers verified : {total_members}")
    print(f"shard failures   : {len(failures)}")
    print(f"meta problems    : {len(meta_problems)}")
    print(f"missing shards   : {absent}")
    for f in meta_problems[:10]:
        print(f"  ! {f}")
    sys.exit(1 if (failures or meta_problems or absent) else 0)


if __name__ == "__main__":
    main()
