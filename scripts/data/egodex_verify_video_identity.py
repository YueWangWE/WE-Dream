#!/usr/bin/env python3
"""Prove packed EgoDex episode videos are byte-identical to the source recordings.

Before replacing a dataset's `videos/` tree with symlinks into the original
EgoDex corpus, we must know the packed copies were plain dereferenced copies of
those same files. This streams each `videos/chunk-NNN.tar` (or walks an extracted
tree), hashes every episode mp4, and compares size + sha256 against
`<egodex_root>/<uid>.mp4` resolved through the uid map.

Usage:
  python egodex_verify_video_identity.py <dataset_root> <uid_map.tsv> \
      [--egodex-root DIR] [--jobs N] [--shards N] [--report FILE]

`--shards N` limits the run to the first N shards for a quick smoke test;
omit it to verify everything.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

CHUNK = 1 << 22
EP_RE = re.compile(r"episode_(\d+)\.mp4$")
DEFAULT_ROOT = "/mnt/fluencefs/datasets/egocentric/egodex"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("uid_map")
    ap.add_argument("--egodex-root", default=DEFAULT_ROOT)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--shards", type=int, default=0, help="0 = all shards")
    ap.add_argument("--report", default=None)
    return ap.parse_args()


def load_uid_map(path: str) -> dict[int, str]:
    out: dict[int, str] = {}
    with open(path) as fh:
        for line in fh:
            idx, uid = line.rstrip("\n").split("\t")
            out[int(idx)] = uid
    return out


def _sha256_stream(read) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    while True:
        buf = read(CHUNK)
        if not buf:
            break
        h.update(buf)
        n += len(buf)
    return h.hexdigest(), n


def check_shard(
    shard: str, uid_map: dict[int, str], egodex_root: str
) -> tuple[str, int, list[str], str]:
    """Compare every mp4 in one shard against its source recording."""
    bad: list[str] = []
    checked = 0
    root = Path(egodex_root)

    def compare(ep_idx: int, packed_digest: str, packed_size: int) -> None:
        uid = uid_map.get(ep_idx)
        if uid is None:
            bad.append(f"episode {ep_idx}: no uid in map")
            return
        src = root / f"{uid}.mp4"
        if not src.is_file():
            bad.append(f"episode {ep_idx}: source missing {src}")
            return
        if src.stat().st_size != packed_size:
            bad.append(
                f"episode {ep_idx} ({uid}): size packed={packed_size} src={src.stat().st_size}"
            )
            return
        with src.open("rb") as fh:
            src_digest, _ = _sha256_stream(fh.read)
        if src_digest != packed_digest:
            bad.append(f"episode {ep_idx} ({uid}): sha256 differs")

    try:
        if shard.endswith(".tar"):
            with tarfile.open(shard, "r|") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    mt = EP_RE.search(m.name)
                    if not mt:
                        continue
                    fh = tf.extractfile(m)
                    if fh is None:
                        continue
                    digest, size = _sha256_stream(fh.read)
                    checked += 1
                    compare(int(mt.group(1)), digest, size)
        else:
            for p in sorted(Path(shard).rglob("episode_*.mp4")):
                mt = EP_RE.search(p.name)
                if not mt:
                    continue
                with p.open("rb") as fh:
                    digest, size = _sha256_stream(fh.read)
                checked += 1
                compare(int(mt.group(1)), digest, size)
    except Exception as e:  # noqa: BLE001
        return shard, checked, bad, f"{type(e).__name__}: {e}"
    return shard, checked, bad, ""


def main() -> None:
    args = parse_args()
    uid_map = load_uid_map(args.uid_map)
    print(f"uid map entries : {len(uid_map)}")

    videos = Path(args.dataset_root) / "videos"
    shards = sorted(str(p) for p in videos.glob("chunk-*.tar"))
    if not shards:
        shards = sorted(str(p) for p in videos.glob("chunk-*") if p.is_dir())
    if args.shards:
        shards = shards[: args.shards]
    print(f"shards to verify: {len(shards)}")

    total = 0
    bad: list[str] = []
    errs: list[str] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(check_shard, s, uid_map, args.egodex_root) for s in shards]
        for fut in as_completed(futs):
            shard, checked, shard_bad, err = fut.result()
            done += 1
            total += checked
            bad.extend(shard_bad)
            if err:
                errs.append(f"{Path(shard).name}: {err}")
                print(f"  FAIL {Path(shard).name}: {err}", flush=True)
            if shard_bad:
                print(f"  MISMATCH in {Path(shard).name}: {len(shard_bad)}", flush=True)
            if done % 10 == 0 or done == len(shards):
                print(
                    f"  {done}/{len(shards)} shards, {total} videos verified, "
                    f"{len(bad)} mismatches",
                    flush=True,
                )

    print(f"\nvideos verified : {total}")
    print(f"mismatches      : {len(bad)}")
    print(f"shard errors    : {len(errs)}")
    for x in (errs + bad)[:20]:
        print(f"  ! {x}")
    if args.report:
        Path(args.report).write_text("\n".join(errs + bad) + "\n")
        print(f"report -> {args.report}")
    sys.exit(1 if (bad or errs) else 0)


if __name__ == "__main__":
    main()
