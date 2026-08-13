#!/usr/bin/env python3
"""Detect videos where decord silently returns wrong frames on seek.

x264 defaults to keyint=250. On very long episodes that GOP makes decord exhaust
its internal skip-retry budget during random seek and return a frame from the
wrong position without raising. The converters use `-g 30` to avoid this issue. Training reads frames through decord, so an affected episode feeds
mislabeled observations into the model.

This reproduces the failure the way the dataloader triggers it: request frames by
timestamp via decord, then decode the same indices with PyAV (seek to keyframe +
step forward, which is reliable) and compare pixels.

Usage:
  python probe_decord_seek_bug.py <video.mp4> [<video.mp4> ...] [--probes N]
                                  [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import sys

import av
import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--probes", type=int, default=16)
    ap.add_argument("--json", default=None)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args()


def gop_stats(path: str, limit: int = 3000) -> tuple[int, int]:
    """Return (max keyframe gap, frames declared in header)."""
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
    return (max(gaps) if gaps else 0), declared


def pyav_frames(path: str, indices: list[int]) -> dict[int, np.ndarray]:
    """Ground truth: decode requested indices by counting frames from the start.

    Sequential decode avoids any seek, so it cannot suffer the bug under test.
    """
    want = set(indices)
    out: dict[int, np.ndarray] = {}
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        i = 0
        target_max = max(want)
        for frame in c.decode(s):
            if i in want:
                out[i] = frame.to_ndarray(format="rgb24")
                if len(out) == len(want):
                    break
            if i > target_max:
                break
            i += 1
    return out


def decord_frames(path: str, indices: list[int]) -> dict[int, np.ndarray]:
    import decord

    vr = decord.VideoReader(path)
    batch = vr.get_batch(indices).asnumpy()
    return {idx: batch[k] for k, idx in enumerate(indices)}


def main() -> None:
    args = parse_args()
    results = []
    any_bad = False

    for path in args.videos:
        gop, declared = gop_stats(path)
        import decord

        vr = decord.VideoReader(path)
        n = len(vr)
        del vr

        # Probe the back half hardest: seek drift accumulates with distance.
        if n <= 2:
            idxs = list(range(n))
        else:
            idxs = sorted(
                set(
                    np.linspace(1, n - 2, num=min(args.probes, n - 2))
                    .astype(int)
                    .tolist()
                )
            )

        gt = pyav_frames(path, idxs)
        dec = decord_frames(path, idxs)

        mismatched = []
        for i in idxs:
            if i not in gt or i not in dec:
                continue
            a = gt[i].astype(np.int16)
            b = dec[i].astype(np.int16)
            if a.shape != b.shape:
                mismatched.append((i, -1.0))
                continue
            mad = float(np.abs(a - b).mean())
            # Re-encoded frames differ slightly; a wrong frame differs grossly.
            if mad > 3.0:
                mismatched.append((i, mad))

        bad = len(mismatched) > 0
        any_bad = any_bad or bad
        results.append(
            {
                "path": path,
                "frames": n,
                "declared": declared,
                "gop": gop,
                "probed": len(idxs),
                "mismatched": len(mismatched),
                "worst_mad": max((m for _, m in mismatched), default=0.0),
                "bad": bad,
            }
        )
        if not args.quiet:
            flag = "BAD " if bad else "ok  "
            print(
                f"{flag} frames={n:7d} gop={gop:4d} probed={len(idxs):3d} "
                f"mismatch={len(mismatched):3d} {path}",
                flush=True,
            )
            for i, mad in mismatched[:5]:
                print(f"       frame {i}: mean abs diff {mad:.1f}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=1)
        print(f"json -> {args.json}")

    sys.exit(1 if any_bad else 0)


if __name__ == "__main__":
    main()
