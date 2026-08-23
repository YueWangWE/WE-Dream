#!/usr/bin/env python3
"""Spot-check a downloaded dataset against the hub by hashing real bytes.

Snapshot verification only compares file sizes, so a block that got corrupted
in transit while keeping its length would pass. This re-downloads a random
sample straight from ModelScope and compares SHA256 against what is on disk,
then decodes sampled videos with decord to prove they are actually readable
rather than merely present.

Two remote layouts are handled:
  * loose files  -- sample individual blobs and compare them one to one.
  * tar shards   -- sample whole shards, then compare every member inside
                    against the already-unpacked file on disk.

Usage:
  python verify_roundtrip_sample.py <repo_id> <dataset_root>
        [--files N] [--shards N] [--decode N] [--strip-prefix DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
import tarfile
import tempfile
from pathlib import Path

from modelscope.hub.file_download import dataset_file_download

CHUNK = 8 << 20


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("repo_id")
    p.add_argument("dataset_root")
    p.add_argument("--files", type=int, default=12, help="Loose blobs to re-download.")
    p.add_argument("--shards", type=int, default=1, help="Tar shards to re-download.")
    p.add_argument("--decode", type=int, default=15, help="Local videos to decode.")
    p.add_argument(
        "--strip-prefix",
        default="",
        help="Nesting dir present remotely but flattened away locally.",
    )
    p.add_argument(
        "--layout",
        choices=["loose", "tar"],
        default="loose",
        help="How the remote publishes payload: individual files or chunk tars.",
    )
    p.add_argument("--endpoint", default="https://www.modelscope.ai")
    p.add_argument("--revision", default="master")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for buf in iter(lambda: fh.read(CHUNK), b""):
            h.update(buf)
    return h.hexdigest()


def sha_stream(fh) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    while True:
        buf = fh.read(CHUNK)
        if not buf:
            break
        h.update(buf)
        n += len(buf)
    return h.hexdigest(), n


def remote_of(local: Path, root: Path, strip: str) -> str:
    """Map a local path back to its remote blob path.

    Sampling from the local tree avoids paging the hub's full file listing,
    which costs minutes on the 69k-file repos and tells us nothing new.
    """
    rel = local.relative_to(root).as_posix()
    return f"{strip}/{rel}" if strip else rel


def sample_local_files(root: Path, n: int, payload: bool = True) -> list[Path]:
    """Pick n payload files, spread across data/ and videos/ chunk dirs.

    `meta/*` is always included: it ships loose even in tar-packed repos, so it
    is the one part a shard comparison would never touch.
    """
    out: list[Path] = []
    if payload:
        out += _sample_payload(root, n)
    for m in sorted((root / "meta").glob("*")):
        if m.is_file():
            out.append(m)
    return out


def _sample_payload(root: Path, n: int) -> list[Path]:
    out: list[Path] = []
    for sub, pattern in (("data", "*.parquet"), ("videos", "*.mp4")):
        d = root / sub
        if not d.is_dir():
            continue
        chunks = sorted(p for p in d.iterdir() if p.is_dir())
        if not chunks:
            continue
        want = max(1, n // 2)
        for c in random.sample(chunks, min(want, len(chunks))):
            # videos/ has an extra video-key level; data/ holds parquet directly.
            pool = sorted(c.glob(pattern)) or [
                f for kd in c.iterdir() if kd.is_dir() for f in sorted(kd.glob(pattern))
            ]
            if pool:
                out.append(random.choice(pool))
    return out


def main() -> None:  # noqa: PLR0912, PLR0915 - linear checklist
    args = parse_args()
    root = Path(args.dataset_root)
    random.seed(args.seed)
    problems: list[str] = []

    print(f"repo : {args.repo_id}")
    print(f"local: {root}")

    with tempfile.TemporaryDirectory(dir="/mnt/cachefs/boqianli/tmp") as td:
        tmp = Path(td)

        picks = [
            remote_of(p, root, args.strip_prefix)
            for p in sample_local_files(root, args.files, payload=args.layout == "loose")
        ]
        if picks:
            print(f"\n-- re-downloading {len(picks)} loose file(s) --")
        for rel in picks:
            lp = root / (
                rel[len(args.strip_prefix) + 1 :]
                if args.strip_prefix and rel.startswith(args.strip_prefix + "/")
                else rel
            )
            got = dataset_file_download(
                dataset_id=args.repo_id, file_path=rel, local_dir=str(tmp),
                revision=args.revision, endpoint=args.endpoint,
            )
            same = sha(Path(got)) == sha(lp)
            print(f"  {'ok  ' if same else 'BAD '} {rel}  ({lp.stat().st_size/2**20:.1f} MiB)")
            if not same:
                problems.append(f"sha256 differs: {rel}")
            Path(got).unlink(missing_ok=True)

        shard_picks: list[str] = []
        if args.layout == "tar" and args.shards > 0:
            # Local data/chunk-007/ implies remote [nest/]data/chunk-007.tar.
            cands = [
                f"{sub}/{c.name}.tar"
                for sub in ("data", "videos")
                if (root / sub).is_dir()
                for c in sorted(p for p in (root / sub).iterdir() if p.is_dir())
            ]
            by_sub: dict[str, list[str]] = {}
            for c in cands:
                by_sub.setdefault(c.split("/")[0], []).append(c)
            for sub, lst in by_sub.items():
                shard_picks += random.sample(lst, min(args.shards, len(lst)))
            shard_picks = [
                f"{args.strip_prefix}/{s}" if args.strip_prefix else s for s in shard_picks
            ]
            print(f"\n-- re-downloading {len(shard_picks)} tar shard(s), comparing members --")
        for rel in shard_picks:
            got = dataset_file_download(
                dataset_id=args.repo_id, file_path=rel, local_dir=str(tmp),
                revision=args.revision, endpoint=args.endpoint,
            )
            # data/chunk-007.tar -> members land under <root>/data/chunk-007/
            subdir = Path(rel).parent.name
            n_ok = n_bad = n_absent = 0
            with tarfile.open(got, "r|") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    lp = root / subdir / m.name
                    if not lp.is_file():
                        n_absent += 1
                        continue
                    fh = tf.extractfile(m)
                    if fh is None:
                        continue
                    digest, _ = sha_stream(fh)
                    if digest == sha(lp):
                        n_ok += 1
                    else:
                        n_bad += 1
                        if n_bad <= 3:
                            print(f"    BAD member {m.name}")
            print(f"  {rel}: members ok={n_ok} bad={n_bad} absent={n_absent}")
            if n_bad or n_absent:
                problems.append(f"{rel}: {n_bad} corrupt, {n_absent} absent members")
            Path(got).unlink(missing_ok=True)

    if args.decode > 0:
        print(f"\n-- decoding {args.decode} local video(s) with decord --")
        try:
            import decord

            vids = []
            vdir = root / "videos"
            # rglob over 300k+ symlink-free files is slow; walk chunk dirs instead.
            chunks = sorted(p for p in vdir.iterdir() if p.is_dir())
            for c in random.sample(chunks, min(args.decode, len(chunks))):
                keydirs = [p for p in c.iterdir() if p.is_dir()]
                if not keydirs:
                    continue
                mp4s = sorted(keydirs[0].glob("*.mp4"))
                if mp4s:
                    vids.append(random.choice(mp4s))
            bad = 0
            for v in vids:
                try:
                    vr = decord.VideoReader(str(v), num_threads=1)
                    n = len(vr)
                    for i in {0, n // 2, n - 1}:
                        fr = vr[i].asnumpy()
                        if fr.ndim != 3 or fr.shape[2] != 3:
                            raise ValueError(f"odd frame shape {fr.shape}")
                except Exception as e:  # noqa: BLE001
                    bad += 1
                    problems.append(f"decode failed: {v.name}: {type(e).__name__}")
                    print(f"  BAD {v.name}: {type(e).__name__}: {e}")
            print(f"  decoded {len(vids) - bad}/{len(vids)} videos (first/middle/last frame)")
        except ImportError:
            print("  skipped (decord unavailable)")

    print()
    if problems:
        print(f"PROBLEMS -- {len(problems)}:")
        for p in problems[:20]:
            print(f"  ! {p}")
        sys.exit(1)
    print("SAMPLE CLEAN -- re-downloaded bytes match local, sampled videos decode")


if __name__ == "__main__":
    main()
