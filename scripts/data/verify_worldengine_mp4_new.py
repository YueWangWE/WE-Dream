#!/usr/bin/env python3
"""Verify the exported WorldEngine MP4s (Step 2 output) before spending GPU hours.

Three independent checks per sampled episode:

1. **Frame count** -- ``len(decord.VideoReader)`` vs the ``num_frames`` the index
   claims from the mcap. A short mp4 silently truncates the episode.
2. **Random-seek fidelity** -- the reason this script exists. Training reads
   frames out of order, and x264's default ``keyint=250`` made decord exhaust its
   internal skip-retry budget on long episodes and *silently return the wrong
   frame* (no exception). We decode a handful of indices twice -- once by random
   access, once by an exhaustive sequential pass with OpenCV (correct by
   construction) -- and flag any mismatch. The converters use ``-g 30`` in the
   ffmpeg calls to fix this; this check is what proves the fix held.
3. **GOP size** -- read the keyframe indices straight from decord and fail when
   the spacing exceeds ``--max_gop``, catching mp4s produced by an older
   exporter without ``-g 30`` even if check 2 happened to sample easy frames.

Example:
    python scripts/data/verify_worldengine_mp4_new.py \
      --index_jsonl data/worldengine_new/index/worldengine_index_mp4.jsonl \
      --sample_episodes 200 --probe_frames 12
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify exported WorldEngine mp4s (frame count, random-seek fidelity, GOP).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--index_jsonl", required=True, help="mp4 index JSONL from Step 2.")
    p.add_argument("--sample_episodes", type=int, default=200,
                   help="How many episodes to check. 0 = all (slow).")
    p.add_argument("--probe_frames", type=int, default=8,
                   help="Random frames per episode compared against a sequential decode.")
    p.add_argument("--max_gop", type=int, default=60,
                   help="Fail when the keyframe interval exceeds this (export uses -g 30).")
    p.add_argument("--mismatch_tol", type=float, default=6.0,
                   help="Max mean abs pixel difference (0-255) between the random-seek "
                        "frame and the sequential-decode frame before it counts as a mismatch.")
    p.add_argument("--long_episode_frames", type=int, default=11000,
                   help="Episodes at least this long are always included in the sample: "
                        "they are where the decord seek bug showed up.")
    p.add_argument("--skip_gop", action="store_true",
                   help="Skip the keyframe-interval check.")
    p.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    p.add_argument("--report_json", default="",
                   help="Where to dump the full report. Default: alongside --index_jsonl as "
                        "'<stem>_verify_mp4.json'. Always written, so the result survives "
                        "even when nobody is watching the console.")
    return p.parse_args()


def _max_gop(vr: Any) -> int:
    """Largest gap between keyframes, in frames (-1 when decord reports none).

    Read from the already-open decord reader rather than shelling out to
    ffprobe: ffprobe is absent from the imageio_ffmpeg bundle, so an external
    probe would silently return "unknown" on exactly the clusters where this
    check matters most.
    """
    try:
        keys = np.asarray(vr.get_key_indices(), dtype=np.int64)
    except Exception:  # noqa: BLE001
        return -1
    if keys.size < 2:
        return -1
    return int(np.diff(np.sort(keys)).max())


def _sequential_reference(path: str, indices: list[int]) -> dict[int, np.ndarray] | None:
    """Ground-truth frames: decode every frame from 0 with OpenCV, keep the wanted ones.

    No seeking at all, so this cannot hit the seek bug we are testing for.
    """
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return None
    want = set(indices)
    stop = max(indices)
    out: dict[int, np.ndarray] = {}
    try:
        for i in range(stop + 1):
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            if i in want:
                out[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return out if len(out) == len(want) else None


def _check_episode(rec: dict[str, Any], args: argparse.Namespace,
                   rng: random.Random) -> dict[str, Any]:
    import decord

    uid = rec.get("episode_uid", "")
    path = rec.get("mp4_path", "")
    expected = int(rec.get("num_frames", -1))
    res: dict[str, Any] = {"episode_uid": uid, "mp4_path": path,
                           "expected_frames": expected, "status": "ok", "notes": []}

    if not path or not Path(path).exists():
        res["status"] = "missing"
        res["notes"].append("mp4 file does not exist")
        return res

    decord.bridge.set_bridge("native")
    try:
        vr = decord.VideoReader(path, num_threads=1)
    except Exception as exc:  # noqa: BLE001
        res["status"] = "unreadable"
        res["notes"].append(f"decord open failed: {type(exc).__name__}: {exc}")
        return res

    n = len(vr)
    res["decoded_frames"] = n
    if expected > 0 and n != expected:
        res["status"] = "frame_count_mismatch"
        res["notes"].append(f"decord reports {n} frames, index claims {expected}")

    if n >= 2:
        k = min(int(args.probe_frames), n)
        indices = sorted(rng.sample(range(n), k))
        ref = _sequential_reference(path, indices)
        if ref is None:
            res["notes"].append("sequential reference decode failed; seek check skipped")
        else:
            worst = 0.0
            bad: list[int] = []
            for idx in indices:
                try:
                    got = vr[idx].asnumpy()
                except Exception as exc:  # noqa: BLE001
                    bad.append(idx)
                    res["notes"].append(f"random access to frame {idx} raised "
                                        f"{type(exc).__name__}: {exc}")
                    continue
                if got.shape != ref[idx].shape:
                    bad.append(idx)
                    res["notes"].append(f"frame {idx} shape {got.shape} != {ref[idx].shape}")
                    continue
                diff = float(np.abs(got.astype(np.float32) - ref[idx].astype(np.float32)).mean())
                worst = max(worst, diff)
                if diff > float(args.mismatch_tol):
                    bad.append(idx)
            res["max_seek_diff"] = round(worst, 3)
            res["probed_frames"] = indices
            if bad:
                res["status"] = "seek_mismatch"
                res["notes"].append(f"random seek returned wrong frames at {bad}")

    if not args.skip_gop:
        gop = _max_gop(vr)
        res["max_gop"] = gop
        if gop < 0:
            res["notes"].append("decord reported no keyframe index; GOP check skipped")
        elif gop > int(args.max_gop):
            if res["status"] == "ok":
                res["status"] = "large_gop"
            res["notes"].append(f"max keyframe interval {gop} > {args.max_gop}; re-export "
                                f"with ffmpeg -g 30 or decord may mis-seek this file")
    del vr
    return res


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    records: list[dict[str, Any]] = []
    with open(args.index_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error") or not rec.get("mp4_exists", False):
                continue
            records.append(rec)

    if not records:
        raise RuntimeError(f"No usable mp4 records in {args.index_jsonl}")

    # Always include the longest episodes: the seek bug is length-dependent, so a
    # uniform sample of a mostly-short dataset would happily miss it.
    long_eps = [r for r in records if int(r.get("num_frames", 0)) >= args.long_episode_frames]
    if args.sample_episodes and args.sample_episodes < len(records):
        rest = [r for r in records if r not in long_eps]
        budget = max(args.sample_episodes - len(long_eps), 0)
        chosen = long_eps + rng.sample(rest, min(budget, len(rest)))
    else:
        chosen = records

    print(f"[verify_mp4] index={args.index_jsonl} usable={len(records)} "
          f"checking={len(chosen)} (long>={args.long_episode_frames}: {len(long_eps)})",
          flush=True)

    results: list[dict[str, Any]] = []
    for i, rec in enumerate(chosen, start=1):
        results.append(_check_episode(rec, args, rng))
        if i % 20 == 0 or i == len(chosen):
            print(f"  checked {i}/{len(chosen)}", flush=True)

    by_status: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_status.setdefault(r["status"], []).append(r)

    print("\n[verify_mp4] summary")
    for status in sorted(by_status):
        print(f"  {status:<22} {len(by_status[status])}")
    diffs = [r["max_seek_diff"] for r in results if "max_seek_diff" in r]
    if diffs:
        print(f"  max_seek_diff: max={max(diffs):.3f} mean={float(np.mean(diffs)):.3f} "
              f"(tolerance {args.mismatch_tol})")
    gops = [r["max_gop"] for r in results if r.get("max_gop", -1) > 0]
    if gops:
        print(f"  max_gop: max={max(gops)} mean={float(np.mean(gops)):.1f}")

    failures = [r for r in results if r["status"] != "ok"]
    for r in failures[:20]:
        print(f"  [{r['status']}] {r['episode_uid'][:60]}: {'; '.join(r['notes'])}")
    if len(failures) > 20:
        print(f"  ... and {len(failures) - 20} more")

    index_path = Path(args.index_jsonl)
    out = (Path(args.report_json) if args.report_json
           else index_path.with_name(index_path.stem + "_verify_mp4.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump({
            "step": "2.5_verify_mp4",
            "index_jsonl": str(index_path.resolve()),
            "args": vars(args),
            "summary": {
                "usable_episodes": len(records),
                "checked_episodes": len(results),
                "long_episodes_forced": len(long_eps),
                "status_counts": {s: len(v) for s, v in sorted(by_status.items())},
                "max_seek_diff_max": max(diffs) if diffs else None,
                "max_gop_max": max(gops) if gops else None,
                "num_failures": len(failures),
                "passed": not failures,
            },
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"  report -> {out}")

    if failures:
        print(f"\n[verify_mp4] FAILED: {len(failures)}/{len(results)} episode(s) need attention")
        raise SystemExit(1)
    print(f"\n[verify_mp4] PASS: all {len(results)} sampled episode(s) look good")


if __name__ == "__main__":
    main()
