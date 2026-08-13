#!/usr/bin/env python3
"""Scan a LeRobot dataset for videos decord cannot seek reliably.

Cheap counterpart to probe_decord_seek_bug.py. Rather than decoding ground truth
with PyAV, this watches decord's own C++ diagnostic ("Failed to skip frames
effectively ... Decoder did not respond after N attempts"), which decord prints to
fd 2 while returning a wrong frame and no error. Catching that line identifies
affected episodes at a fraction of the cost, so it can sweep whole datasets.

Because the warning is emitted from C++, fd 2 is redirected at the OS level;
contextlib.redirect_stderr would not see it.

Usage:
  python scan_decord_seek_bug.py <dataset_root> [--probes N] [--jobs N]
                                [--min-frames N] [--limit N] [--out FILE]

Reports one line per affected episode plus the GOP and frame count.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

WARN_RE = re.compile(r"Failed to skip frames|did not respond|seeking failed|Aborting skip")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("--video-key", default="observation.images.front")
    ap.add_argument("--probes", type=int, default=48)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--min-frames", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def episode_lengths(root: Path) -> list[tuple[int, int]]:
    out = []
    with (root / "meta/episodes.jsonl").open() as fh:
        for line in fh:
            d = json.loads(line)
            out.append((d["episode_index"], d["length"]))
    return out


def video_path(root: Path, ep: int, key: str, chunks: int) -> Path:
    return root / f"videos/chunk-{ep // chunks:03d}/{key}/episode_{ep:06d}.mp4"


def probe(task: tuple[int, str, int]) -> dict:
    """Read frames through decord while capturing its fd-2 diagnostics."""
    ep, path, probes = task
    import numpy as np

    saved = os.dup(2)
    tmp = tempfile.TemporaryFile()
    os.dup2(tmp.fileno(), 2)
    warned = False
    n = 0
    gop = 0
    err = ""
    try:
        import decord

        vr = decord.VideoReader(path)
        n = len(vr)
        if n > 2:
            idxs = sorted(
                set(np.linspace(1, n - 2, num=min(probes, n - 2)).astype(int).tolist())
            )
            # Mirror the dataloader: resolve timestamps, then batch-fetch.
            vr.get_frame_timestamp(range(n))
            vr.get_batch(idxs)
        del vr
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        tmp.seek(0)
        text = tmp.read().decode("utf-8", "replace")
        tmp.close()
        warned = bool(WARN_RE.search(text))

    if warned or err:
        try:
            import av

            with av.open(path) as c:
                s = c.streams.video[0]
                kf = []
                i = 0
                for p in c.demux(s):
                    if p.is_keyframe:
                        kf.append(i)
                    i += 1
                    if i >= 1500:
                        break
                gaps = [b - a for a, b in zip(kf, kf[1:])]
                gop = max(gaps) if gaps else 0
        except Exception:  # noqa: BLE001
            pass

    return {"episode": ep, "path": path, "frames": n, "gop": gop, "warned": warned, "error": err}


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root)
    info = json.loads((root / "meta/info.json").read_text())
    chunks = int(info["chunks_size"])

    eps = episode_lengths(root)
    if args.min_frames:
        eps = [(e, L) for e, L in eps if L >= args.min_frames]
    eps.sort(key=lambda x: -x[1])
    if args.limit:
        eps = eps[: args.limit]
    print(f"episodes to scan: {len(eps)} (longest {eps[0][1] if eps else 0} frames)")

    tasks = []
    missing = []
    for ep, _ in eps:
        p = video_path(root, ep, args.video_key, chunks)
        if p.is_file():
            tasks.append((ep, str(p), args.probes))
        else:
            missing.append(ep)
    if missing:
        print(f"WARNING: {len(missing)} videos missing on disk (e.g. {missing[:3]})")

    hits: list[dict] = []
    errors: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(probe, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            if r["error"]:
                errors.append(r)
                print(f"  ERROR ep={r['episode']}: {r['error']}", flush=True)
            elif r["warned"]:
                hits.append(r)
                print(
                    f"  BAD ep={r['episode']:06d} frames={r['frames']} gop={r['gop']}",
                    flush=True,
                )
            if done % 50 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} scanned, {len(hits)} affected", flush=True)

    print(f"\nscanned  : {len(tasks)}")
    print(f"affected : {len(hits)}")
    print(f"errors   : {len(errors)}")
    if hits:
        fr = [h["frames"] for h in hits]
        print(f"affected frame range: {min(fr)} .. {max(fr)}")

    if args.out:
        with open(args.out, "w") as fh:
            for h in sorted(hits + errors, key=lambda x: x["episode"]):
                fh.write(json.dumps(h) + "\n")
        print(f"out -> {args.out}")
    sys.exit(1 if (hits or errors) else 0)


if __name__ == "__main__":
    main()
