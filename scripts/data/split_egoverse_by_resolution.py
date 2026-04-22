"""Split EgoVerse LeRobot dataset into two folders by video resolution.

Groups parquet+video pairs by actual mp4 resolution (read via cv2.VideoCapture
header, no decoding). Each group is moved to a new directory with preserved
chunk structure. After this, run compact_egoverse_lerobot_idx.py on each
output dir to renumber episode_idx to be contiguous.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2 as cv


def parse_idx(p: Path) -> int:
    return int(p.stem.split("_")[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source LeRobot dataset root")
    ap.add_argument("--video_key", default="front")
    ap.add_argument("--chunk_size", type=int, default=1000)
    ap.add_argument("--apply", action="store_true", help="Actually move files (default: dry-run)")
    args = ap.parse_args()

    src = Path(args.src)
    print(f"[split] src={src}, mode={'APPLY' if args.apply else 'DRY-RUN'}")

    # 1. Scan all videos, group by resolution
    print("[split] scanning resolutions...")
    groups: dict[tuple[int, int], list[tuple[int, Path, Path]]] = defaultdict(list)
    n_scanned = 0
    videos_dir = src / "videos"
    data_dir = src / "data"
    for vp in sorted(videos_dir.rglob("episode_*.mp4")):
        idx = parse_idx(vp)
        chunk = idx // args.chunk_size
        pp = data_dir / f"chunk-{chunk:03d}/episode_{idx:06d}.parquet"
        if not pp.exists():
            print(f"[split] WARN: missing parquet for {vp.name}, skipping")
            continue
        cap = cv.VideoCapture(str(vp))
        w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        groups[(w, h)].append((idx, pp, vp))
        n_scanned += 1
        if n_scanned % 5000 == 0:
            print(f"  scanned {n_scanned}...", flush=True)

    print(f"[split] resolution groups:")
    for (w, h), items in sorted(groups.items()):
        print(f"  {w}x{h}: {len(items)} episodes")

    # 2. Plan destination dirs
    base_name = src.name  # e.g. egoverse_latent_pretrain_lerobot
    parent = src.parent
    dst_by_group: dict[tuple[int, int], Path] = {}
    for (w, h), _ in groups.items():
        dst = parent / f"{base_name}_{h}"
        dst_by_group[(w, h)] = dst
        print(f"  -> {dst}")

    if not args.apply:
        print("[split] dry-run. Re-run with --apply to move files.")
        return

    # 3. Copy files to dst (keeping original chunk layout; compact_idx script will renumber later).
    # Skips files that already exist at destination with matching size (resume support).
    for (w, h), items in groups.items():
        dst = dst_by_group[(w, h)]
        print(f"[split] copying {len(items)} files to {dst}...")
        skipped = 0
        for i, (idx, pp, vp) in enumerate(items):
            chunk = idx // args.chunk_size
            pp_dst = dst / f"data/chunk-{chunk:03d}/episode_{idx:06d}.parquet"
            vp_dst = dst / f"videos/chunk-{chunk:03d}/observation.images.{args.video_key}/episode_{idx:06d}.mp4"
            pp_dst.parent.mkdir(parents=True, exist_ok=True)
            vp_dst.parent.mkdir(parents=True, exist_ok=True)
            # Resume: skip if dst exists with matching size.
            if (pp_dst.exists() and pp_dst.stat().st_size == pp.stat().st_size
                    and vp_dst.exists() and vp_dst.stat().st_size == vp.stat().st_size):
                skipped += 1
            else:
                shutil.copy2(pp, pp_dst)
                shutil.copy2(vp, vp_dst)
            if (i + 1) % 5000 == 0:
                print(f"  processed {i + 1}/{len(items)} (skipped {skipped})", flush=True)
        print(f"[split] {dst.name}: copied {len(items) - skipped}, skipped {skipped}")

    # 4. Copy meta dir to each dst (without stats.json which needs recomputing).
    meta_src = src / "meta"
    for (w, h), dst in dst_by_group.items():
        meta_dst = dst / "meta"
        meta_dst.mkdir(parents=True, exist_ok=True)
        # Copy info.json, modality.json, embodiment.json (will be partially overwritten below)
        for f in ["info.json", "modality.json", "embodiment.json", "tasks.jsonl"]:
            src_f = meta_src / f
            if src_f.exists():
                shutil.copy2(src_f, meta_dst / f)
        print(f"[split] copied meta shell to {meta_dst} (stats.json / episodes.jsonl need to be recomputed)")

    print("[split] done. Source untouched.")
    print("[split] Next steps per output dir:")
    for dst in dst_by_group.values():
        print(f"  1. python scripts/data/compact_egoverse_lerobot_idx.py --root {dst} --apply")
        print(f"  2. Edit {dst}/meta/embodiment.json to a unique tag")
        print(f"  3. Re-run convert_lerobot_to_gear.py on {dst} to regen stats/episodes/tasks")


if __name__ == "__main__":
    main()
