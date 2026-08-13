#!/usr/bin/env python3
"""Sample a LeRobot dataset's videos and report keyframe interval vs length.

decord's silent-wrong-frame failure needs two ingredients: a large GOP and a long
episode. Before deciding what to re-encode we need to know which datasets were
written with x264's default keyint=250 and how that correlates with length, so
this samples episodes across the length distribution and reports both.

Usage:
  python survey_video_gop.py <dataset_root> [<dataset_root> ...]
                             [--per-bucket N] [--jobs N]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BUCKETS = [(0, 1000), (1000, 3000), (3000, 6000), (6000, 11000), (11000, 10**9)]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--per-bucket", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--video-key", default="observation.images.front")
    return ap.parse_args()


def gop_of(path: str, limit: int = 2000) -> tuple[int, int, int]:
    """Return (max keyframe gap, keyframes seen, frames declared in header)."""
    import av

    try:
        with av.open(path) as c:
            s = c.streams.video[0]
            declared = s.frames
            kf = []
            n = 0
            for p in c.demux(s):
                if p.is_keyframe:
                    kf.append(n)
                n += 1
                if n >= limit:
                    break
        gaps = [b - a for a, b in zip(kf, kf[1:])]
        return (max(gaps) if gaps else 0), len(kf), declared
    except Exception:  # noqa: BLE001
        return -1, 0, 0


def main() -> None:
    args = parse_args()
    for rs in args.roots:
        root = Path(rs)
        info = json.loads((root / "meta/info.json").read_text())
        ch = info["chunks_size"]
        tpl = info["video_path"]

        eps = []
        with (root / "meta/episodes.jsonl").open() as fh:
            for line in fh:
                d = json.loads(line)
                eps.append((d["episode_index"], d["length"]))

        print(f"\n########## {root.name} ({len(eps)} episodes) ##########")
        print(f"{'长度区间':>16s} {'样本':>5s} {'GOP值':>22s} {'最长帧数':>9s}")
        for lo, hi in BUCKETS:
            sel = [e for e in eps if lo <= e[1] < hi]
            if not sel:
                print(f"{f'{lo}-{hi}':>16s} {'0':>5s} {'(无)':>22s}")
                continue
            sel.sort(key=lambda x: -x[1])
            picks = sel[: args.per_bucket]
            tasks = [
                str(
                    root
                    / tpl.format(
                        episode_chunk=e // ch, episode_index=e, video_key=args.video_key
                    )
                )
                for e, _ in picks
            ]
            gops = []
            with ProcessPoolExecutor(max_workers=args.jobs) as ex:
                futs = {ex.submit(gop_of, t): t for t in tasks}
                for fut in as_completed(futs):
                    g, _, _ = fut.result()
                    gops.append(g)
            uniq = sorted(set(gops))
            label = f"{min(gops)}..{max(gops)}" if len(uniq) > 1 else str(uniq[0])
            print(
                f"{f'{lo}-{hi}':>16s} {len(picks):>5d} {label:>22s} {picks[0][1]:>9d}"
            )


if __name__ == "__main__":
    main()
