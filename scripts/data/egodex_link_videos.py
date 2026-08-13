#!/usr/bin/env python3
"""Materialise a dataset's videos/ tree as symlinks into the EgoDex corpus.

The EgoDex-derived LeRobot datasets carry dereferenced copies of the original
recordings, which duplicates ~1.6 TiB per dataset. Since the packed copies were
proven byte-identical (see egodex_verify_video_identity.py), the tree can instead
point at `<egodex_root>/<uid>.mp4` resolved through the uid map.

Layout written matches `meta/info.json["video_path"]` exactly, because the
dataloader formats that template and hands the result straight to decord:
  videos/chunk-{episode_index // chunks_size:03d}/<video_key>/episode_{index:06d}.mp4

Absolute link targets are used so the tree keeps working regardless of where the
dataset directory is mounted or bind-mounted inside a container.

Usage:
  python egodex_link_videos.py <dataset_root> <uid_map.tsv>
                               [--egodex-root DIR] [--video-key KEY] [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_ROOT = "/mnt/fluencefs/datasets/egocentric/egodex"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("uid_map")
    ap.add_argument("--egodex-root", default=DEFAULT_ROOT)
    ap.add_argument("--video-key", default="observation.images.front")
    ap.add_argument("--force", action="store_true", help="Replace existing links.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root)
    src_root = Path(args.egodex_root)

    info = json.loads((root / "meta/info.json").read_text())
    chunks = int(info["chunks_size"])
    template = info["video_path"]
    print(f"video_path template: {template}")
    print(f"chunks_size        : {chunks}")

    uid_map: dict[int, str] = {}
    with open(args.uid_map) as fh:
        for line in fh:
            idx, uid = line.rstrip("\n").split("\t")
            uid_map[int(idx)] = uid

    episodes = []
    with (root / "meta/episodes.jsonl").open() as fh:
        for line in fh:
            episodes.append(json.loads(line)["episode_index"])
    print(f"episodes           : {len(episodes)}")

    made = skipped = 0
    problems: list[str] = []
    made_dirs: set[Path] = set()

    for ep in episodes:
        uid = uid_map.get(ep)
        if uid is None:
            problems.append(f"episode {ep}: missing from uid map")
            continue
        src = src_root / f"{uid}.mp4"
        if not src.is_file():
            problems.append(f"episode {ep}: source missing {src}")
            continue

        rel = template.format(
            episode_chunk=ep // chunks, episode_index=ep, video_key=args.video_key
        )
        dst = root / rel
        parent = dst.parent
        if parent not in made_dirs:
            parent.mkdir(parents=True, exist_ok=True)
            made_dirs.add(parent)

        if dst.is_symlink() or dst.exists():
            if not args.force:
                skipped += 1
                continue
            dst.unlink()
        dst.symlink_to(src)
        made += 1
        if made % 25000 == 0:
            print(f"  {made} links created", flush=True)

    print(f"\nlinks created : {made}")
    print(f"pre-existing  : {skipped}")
    print(f"problems      : {len(problems)}")
    for p in problems[:20]:
        print(f"  ! {p}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
