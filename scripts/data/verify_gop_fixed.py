#!/usr/bin/env python3
"""Confirm every long episode video ended up with a small GOP.

Companion check to reencode_long_videos.py. Sampling can miss a straggler, so
this inspects each candidate exhaustively. It only demuxes the opening packets of
each file (keyframe spacing is regular, so a short prefix settles it), making a
full sweep affordable where a decode-based scan would not be.

Usage:
  python verify_gop_fixed.py <dataset_root> [--min-frames N] [--max-gop N]
                             [--jobs N]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("--video-key", default="observation.images.front")
    ap.add_argument("--min-frames", type=int, default=3000)
    ap.add_argument("--max-gop", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--prefix-packets", type=int, default=1200)
    return ap.parse_args()


def check(task: tuple[int, str, int]) -> tuple[int, int, int, str]:
    ep, path, limit = task
    try:
        import av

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
        return ep, (max(gaps) if gaps else 0), declared, ""
    except Exception as e:  # noqa: BLE001
        return ep, -1, 0, f"{type(e).__name__}: {e}"


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root)
    info = json.loads((root / "meta/info.json").read_text())
    ch = info["chunks_size"]
    tpl = info["video_path"]

    tasks = []
    with (root / "meta/episodes.jsonl").open() as fh:
        for line in fh:
            d = json.loads(line)
            if d["length"] <= args.min_frames:
                continue
            ep = d["episode_index"]
            p = root / tpl.format(
                episode_chunk=ep // ch, episode_index=ep, video_key=args.video_key
            )
            tasks.append((ep, str(p), args.prefix_packets))

    print(f"{root.name}: checking {len(tasks)} videos longer than {args.min_frames} frames")

    bad: list[str] = []
    errs: list[str] = []
    worst = 0
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(check, t) for t in tasks]
        for fut in as_completed(futs):
            ep, gop, declared, err = fut.result()
            done += 1
            if err:
                errs.append(f"episode {ep}: {err}")
            elif gop > args.max_gop:
                bad.append(f"episode {ep}: gop {gop} (frames {declared})")
                print(f"  STILL BAD ep={ep} gop={gop}", flush=True)
            else:
                worst = max(worst, gop)
            if done % 1000 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} checked, {len(bad)} still large", flush=True)

    print(f"checked        : {len(tasks)}")
    print(f"gop > {args.max_gop:<9d}: {len(bad)}")
    print(f"errors         : {len(errs)}")
    print(f"largest gop ok : {worst}")
    for x in (bad + errs)[:20]:
        print(f"  ! {x}")
    sys.exit(1 if (bad or errs) else 0)


if __name__ == "__main__":
    main()
