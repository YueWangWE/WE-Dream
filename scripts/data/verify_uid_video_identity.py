#!/usr/bin/env python3
"""Confirm that a shared `source_episode_uid` really points at the same source video.

`verify_task_language_consistency.py` joins the handaction and latentaction builds on
`source_episode_uid`. That join is only meaningful if the uid is trustworthy, so this script
samples shared uids and compares decoded frames from the two builds pixel-wise.

The latentaction builds are one frame shorter, so each pair is scored under both a zero-frame
and a one-frame offset; the better of the two is reported.

Usage:
    python scripts/data/verify_uid_video_identity.py --pair 480 --samples 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PAIRS = {
    "egodex": ("egodex_handaction", "egodex_latentaction"),
    "480": ("egoverse_aria_scale_480_handaction", "egoverse_480_latentaction"),
    "360": ("egoverse_mecka_bimanual_360_handaction", "egoverse_360_latentaction"),
}

# Frames sampled as a fraction of the shorter clip; endpoints avoided so an off-by-one
# at either boundary does not dominate the score.
PROBE_FRACTIONS = (0.1, 0.35, 0.6, 0.85)


def video_path(root: Path, name: str, ep: int) -> Path:
    return root / name / "videos" / f"chunk-{ep // 1000:03d}" / "observation.images.front" / f"episode_{ep:06d}.mp4"


def parquet_path(root: Path, name: str, ep: int) -> Path:
    return root / name / "data" / f"chunk-{ep // 1000:03d}" / f"episode_{ep:06d}.parquet"


def read_episode_meta(root: Path, name: str, ep: int) -> dict:
    table = pq.ParquetFile(parquet_path(root, name, ep)).read(
        columns=["source_episode_uid", "annotation.task"]
    )
    return {
        "uid": table.column("source_episode_uid")[0].as_py(),
        "task": table.column("annotation.task")[0].as_py(),
        "n_rows": table.num_rows,
    }


def grab_frames(path: Path, indices: list[int]) -> np.ndarray:
    import decord

    reader = decord.VideoReader(str(path), num_threads=2)
    idx = [min(i, len(reader) - 1) for i in indices]
    return reader.get_batch(idx).asnumpy().astype(np.float32)


def frame_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean absolute difference (0-255 scale) and PSNR over a batch of frames."""
    mad = float(np.abs(a - b).mean())
    mse = float(((a - b) ** 2).mean())
    psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
    return mad, psnr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/cachefs/boqianli/projects/psi-brain/datasets"))
    parser.add_argument("--cache", type=Path, default=Path("/mnt/cachefs/boqianli/projects/psi-brain/work/task_check_cache"))
    parser.add_argument("--pair", choices=list(PAIRS), required=True)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mad-threshold", type=float, default=6.0,
                        help="mean abs pixel diff above which a pair is called a mismatch")
    args = parser.parse_args()

    a_name, b_name = PAIRS[args.pair]

    def uid_map(name: str) -> dict[str, int]:
        cache = args.cache / f"{name}.json"
        if not cache.exists():
            print(f"missing scan cache {cache}; run verify_task_language_consistency.py first")
            sys.exit(2)
        recs = json.loads(cache.read_text())["records"]
        return {r["source_episode_uid"]: r["episode_index"] for r in recs if "error" not in r}

    ua, ub = uid_map(a_name), uid_map(b_name)
    shared = sorted(set(ua) & set(ub))
    print(f"shared uids: {len(shared)}")

    rng = random.Random(args.seed)
    # Prefer uids where episode_index differs: those are the cases where a uid-based join
    # and a naive index-based join disagree, so they carry the most information.
    shifted = [u for u in shared if ua[u] != ub[u]]
    aligned = [u for u in shared if ua[u] == ub[u]]
    print(f"  of which episode_index differs: {len(shifted)}, matches: {len(aligned)}")

    n_shift = min(len(shifted), args.samples * 2 // 3) if shifted else 0
    picks = rng.sample(shifted, n_shift) if n_shift else []
    picks += rng.sample(aligned, min(len(aligned), args.samples - len(picks)))

    bad = []
    for uid in picks:
        ea, eb = ua[uid], ub[uid]
        ma = read_episode_meta(args.root, a_name, ea)
        mb = read_episode_meta(args.root, b_name, eb)
        n = min(ma["n_rows"], mb["n_rows"])
        probes = sorted({max(0, min(n - 1, int(f * n))) for f in PROBE_FRACTIONS})

        try:
            fa = grab_frames(video_path(args.root, a_name, ea), probes)
            best = None
            for offset in (0, 1, -1):
                shifted_probes = [max(0, p + offset) for p in probes]
                fb = grab_frames(video_path(args.root, b_name, eb), shifted_probes)
                mad, psnr = frame_stats(fa, fb)
                if best is None or mad < best[0]:
                    best = (mad, psnr, offset)
            mad, psnr, offset = best
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR uid={uid} ep {ea}/{eb}: {type(exc).__name__}: {exc}")
            bad.append(uid)
            continue

        flag = "OK  " if mad <= args.mad_threshold else "FAIL"
        if mad > args.mad_threshold:
            bad.append(uid)
        same_task = ma["task"] == mb["task"]
        print(
            f"  {flag} uid={uid}  ep {ea} vs {eb}  frames {ma['n_rows']}/{mb['n_rows']}  "
            f"MAD={mad:6.3f} PSNR={psnr:5.1f}dB offset={offset:+d}  task_same={same_task}"
        )
        if not same_task:
            print(f"        A: {ma['task']!r}")
            print(f"        B: {mb['task']!r}")

    print(
        f"\nRESULT: {len(picks) - len(bad)}/{len(picks)} sampled uids decode to the same video"
        + ("" if not bad else f"; suspicious: {bad[:5]}")
    )
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
