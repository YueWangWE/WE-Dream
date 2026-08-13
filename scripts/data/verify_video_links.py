#!/usr/bin/env python3
"""Verify a symlinked videos/ tree is complete, correct and usable for training.

Checks four independent layers, because a link tree can be structurally perfect
and still break training:

1. Structure  - one link per episode at the exact path info.json's template
                produces, nothing missing and nothing extra.
2. Target     - each link resolves to a regular readable file, and (when a uid map
                is given) to precisely the file that map dictates.
3. Coverage   - the video holds enough frames for the timestamps stored in the
                episode's parquet. The dataloader maps timestamps to indices with
                argmin, so a short video silently yields the wrong frame instead
                of an error; that is the failure mode this catches.
4. Decode     - decord opens the file and returns the requested frames without
                emitting its seek/skip diagnostics.

Layers 3 and 4 are the expensive ones and can be sampled with --sample.

Usage:
  python verify_video_links.py <dataset_root> [--uid-map F] [--egodex-root D]
                               [--sample N] [--jobs N] [--report F]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

WARN_RE = re.compile(r"Failed to skip frames|did not respond|seeking failed|Aborting skip")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("--uid-map", default=None)
    ap.add_argument("--egodex-root", default="/mnt/fluencefs/datasets/egocentric/egodex")
    ap.add_argument("--video-key", default="observation.images.front")
    ap.add_argument("--sample", type=int, default=3000, help="0 = all episodes")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", default=None)
    return ap.parse_args()


def deep_check(task: tuple[int, str, str, float]) -> dict:
    """Coverage + decode check for one episode."""
    ep, video, parquet, fps = task
    out = {"episode": ep, "problem": ""}
    try:
        import numpy as np
        import pandas as pd

        ts = pd.read_parquet(parquet, columns=["timestamp"])["timestamp"].to_numpy()
        need = int(round(float(ts.max()) * fps)) + 1

        saved = os.dup(2)
        tmp = tempfile.TemporaryFile()
        os.dup2(tmp.fileno(), 2)
        try:
            import decord

            vr = decord.VideoReader(video)
            n = len(vr)
            frame_ts = vr.get_frame_timestamp(range(n))
            idxs = np.abs(frame_ts[:, :1] - ts).argmin(axis=0)
            # Sparse fetch keeps memory bounded while still exercising seek.
            probe = sorted(set(idxs[:: max(1, len(idxs) // 24)].tolist()))
            vr.get_batch(probe)
            del vr
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            tmp.seek(0)
            noise = tmp.read().decode("utf-8", "replace")
            tmp.close()

        out["frames"] = n
        out["need"] = need
        if n < need:
            out["problem"] = f"video has {n} frames but parquet needs {need}"
        elif WARN_RE.search(noise):
            out["problem"] = "decord emitted seek/skip warning"
        else:
            # Largest gap between a wanted timestamp and the frame actually chosen.
            drift = float(np.abs(frame_ts[idxs, 0] - ts).max())
            out["drift"] = drift
            if drift > 1.0 / fps:
                out["problem"] = f"timestamp drift {drift:.4f}s exceeds one frame"
    except Exception as e:  # noqa: BLE001
        out["problem"] = f"{type(e).__name__}: {e}"
    return out


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root)
    info = json.loads((root / "meta/info.json").read_text())
    chunks = int(info["chunks_size"])
    template = info["video_path"]
    data_template = info["data_path"]
    fps = float(info["fps"])

    episodes = []
    with (root / "meta/episodes.jsonl").open() as fh:
        for line in fh:
            episodes.append(json.loads(line)["episode_index"])

    uid_map: dict[int, str] = {}
    if args.uid_map:
        with open(args.uid_map) as fh:
            for line in fh:
                idx, uid = line.rstrip("\n").split("\t")
                uid_map[int(idx)] = uid

    print(f"episodes           : {len(episodes)}")
    print(f"video_path template: {template}")

    # ---- layers 1 & 2: structure + target, over every episode ----
    problems: list[str] = []
    n_links = n_plain = 0
    src_root = Path(args.egodex_root)
    for ep in episodes:
        rel = template.format(
            episode_chunk=ep // chunks, episode_index=ep, video_key=args.video_key
        )
        p = root / rel
        if p.is_symlink():
            n_links += 1
            target = Path(os.readlink(p))
            if uid_map:
                want = src_root / f"{uid_map[ep]}.mp4"
                if target != want:
                    problems.append(f"episode {ep}: link -> {target}, expected {want}")
                    continue
            if not target.is_absolute():
                problems.append(f"episode {ep}: relative link target {target}")
                continue
            if not target.is_file():
                problems.append(f"episode {ep}: dangling link -> {target}")
                continue
            if target.stat().st_size == 0:
                problems.append(f"episode {ep}: empty target {target}")
        elif p.is_file():
            n_plain += 1
        else:
            problems.append(f"episode {ep}: no video at {rel}")

    print(f"symlinks           : {n_links}")
    print(f"plain files        : {n_plain}")
    print(f"structure/target problems: {len(problems)}")

    # Anything in videos/ that no episode points at would be dead weight.
    on_disk = sum(1 for _ in (root / "videos").rglob("episode_*.mp4"))
    print(f"videos on disk     : {on_disk} (expected {len(episodes)})")
    if on_disk != len(episodes):
        problems.append(f"videos/ holds {on_disk} files but there are {len(episodes)} episodes")

    # ---- layers 3 & 4: coverage + decode ----
    picks = episodes if args.sample == 0 else episodes[:]
    if args.sample and args.sample < len(picks):
        random.Random(args.seed).shuffle(picks)
        picks = picks[: args.sample]
    print(f"\ndeep-checking {len(picks)} episodes (coverage + decode)...")

    tasks = []
    for ep in picks:
        v = root / template.format(
            episode_chunk=ep // chunks, episode_index=ep, video_key=args.video_key
        )
        q = root / data_template.format(episode_chunk=ep // chunks, episode_index=ep)
        tasks.append((ep, str(v), str(q), fps))

    deep_bad: list[str] = []
    worst_drift = 0.0
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(deep_check, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            if r["problem"]:
                deep_bad.append(f"episode {r['episode']}: {r['problem']}")
                print(f"  BAD ep={r['episode']}: {r['problem']}", flush=True)
            else:
                worst_drift = max(worst_drift, r.get("drift", 0.0))
            if done % 250 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} checked, {len(deep_bad)} bad", flush=True)

    print(f"\ndeep-check bad     : {len(deep_bad)}")
    print(f"worst frame drift  : {worst_drift * 1000:.2f} ms (one frame = {1000 / fps:.2f} ms)")

    allp = problems + deep_bad
    print(f"TOTAL PROBLEMS     : {len(allp)}")
    for x in allp[:20]:
        print(f"  ! {x}")
    if args.report:
        Path(args.report).write_text("\n".join(allp) + "\n")
        print(f"report -> {args.report}")
    sys.exit(1 if allp else 0)


if __name__ == "__main__":
    main()
