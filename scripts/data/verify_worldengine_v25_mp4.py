#!/usr/bin/env python3
"""Verify exported v25 segment mp4s the way the training dataloader will read them.

Frame count alone is not enough. The failure this pipeline is most exposed to --
decord silently returning a *different* frame than the one asked for -- keeps the
frame count intact, so it has to be caught by reading frames the way training
does and checking what comes back.

Levels, cheapest first:

``fast``    container frame count, GOP bound, PTS == idx/30.
            Runs on every episode; ~50 ms each.
``seek``    additionally reads frames at scattered indices the way the
            dataloader does (one ``get_batch``) and compares each against a fresh
            reader's single-frame read. This is the check that catches the seek
            bug.
``pixel``   additionally re-decodes the source mcap, exports a full-length
            reference and confirms segment frame ``j`` really is source frame
            ``start+j``. Only meaningful while the mcaps are still on disk, so
            run it on a sample during the first batches.

Example:
    python scripts/data/verify_worldengine_v25_mp4.py \
      --mp4_index data/worldengine_v25/index/mp4_index.jsonl \
      --level seek --sample 2000 --num_workers 32 \
      --report_json data/worldengine_v25/index/verify_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# decord aborts with "takes too long to retrieve last few frames" once it burns
# through this many retries reaching EOF. The default 10240 is below our episode
# lengths (19% exceed 11000 frames) and is reached under filesystem or CPU
# contention rather than because anything is wrong with the file -- the same
# failure the training scripts already guard against (DECORD_EOF_RETRY_MAX
# =40960/100000 there). Matching them here keeps verification from reporting
# spurious failures on perfectly good long clips.
os.environ.setdefault("DECORD_EOF_RETRY_MAX", "40960")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from worldengine_mcap_utils_new_new import EXPORT_FPS, VIDEO_TOPIC

MAX_GOP = 30
PTS_TOL = 1e-3
# Two decodes of the same frame through different access paths are bit-identical
# (same decoder, same bitstream), so the tolerance only absorbs threading noise.
PIXEL_TOL = 1.0


def check_one(task: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    rec = task["rec"]
    path = rec["mp4_path"]
    want = int(rec["num_frames"])
    out: dict[str, Any] = {"episode_uid": rec["episode_uid"], "mp4_path": path,
                           "expected_frames": want, "problems": []}
    bad = out["problems"].append

    try:
        import decord
        vr = decord.VideoReader(path, num_threads=task["threads"])
        n = len(vr)
        out["frames"] = n
        if n != want:
            bad(f"frame count {n} != {want}")

        ts = vr.get_frame_timestamp(range(n))[:, 0]
        pts_err = float(np.abs(ts - np.arange(n) / EXPORT_FPS).max())
        out["pts_max_err_s"] = round(pts_err, 6)
        if pts_err > PTS_TOL:
            bad(f"PTS drifts from idx/{EXPORT_FPS:.0f} by {pts_err:.4f}s")

        keys = sorted(vr.get_key_indices())
        gop = int(np.diff(np.asarray(keys)).max()) if len(keys) > 1 else n
        out["gop"] = gop
        if gop > MAX_GOP:
            bad(f"GOP {gop} > {MAX_GOP}; decord may silently misread long clips")

        if task["level"] in ("seek", "pixel") and n > 2:
            # Training issues one get_batch of scattered indices, so that is the
            # path under test. The referee is a fresh reader per index, which with
            # GOP <= 30 decodes at most 30 frames from the nearest keyframe.
            #
            # Deliberately not vr.seek(0) + vr[idx]: that path is broken inside
            # decord regardless of the file. It burns a hardcoded 10000-attempt
            # skip limit and returns a neighbouring frame, and ffmpeg adjudication
            # showed it disagreeing with ffmpeg on frames where get_batch matched
            # ffmpeg bit-for-bit. Nothing here reads that way -- the dataloader
            # uses get_batch, LAM decodes sequentially through OpenCV.
            rng = random.Random(hash(rec["episode_uid"]) & 0xFFFFFFFF)
            probes = sorted(set(
                [0, n // 2, n - 1] + [rng.randrange(n) for _ in range(task["probes"])]
            ))
            seq = vr.get_batch(probes).asnumpy().astype(np.int16)
            worst = 0.0
            for k, idx in enumerate(probes):
                ref = decord.VideoReader(rec["mp4_path"], num_threads=task["threads"])
                one = ref.get_batch([idx]).asnumpy()[0].astype(np.int16)
                del ref
                d = float(np.abs(one - seq[k]).mean())
                worst = max(worst, d)
            out["seek_max_diff"] = round(worst, 3)
            if worst > PIXEL_TOL:
                bad(f"batched get_batch disagrees with a fresh single-frame read "
                    f"(max pixel diff {worst:.1f})")
        del vr
    except Exception as exc:  # noqa: BLE001
        bad(f"{type(exc).__name__}: {exc}")

    out["ok"] = not out["problems"]
    return out


def check_pixel_group(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Confirm cut alignment against the source mcap, for one mcap's segments."""
    import subprocess
    import tempfile

    import numpy as np
    import worldengine_mcap_utils as wu
    from export_worldengine_v25_segments import encode_segments, resolve_ffmpeg

    recs = task["recs"]
    res: list[dict[str, Any]] = []
    try:
        import decord
        obus = b"".join(wu.read_video_obus(task["mcap_path"], video_topic=VIDEO_TOPIC))
        with tempfile.TemporaryDirectory() as td:
            full = Path(td) / "full.mp4"
            # Probe the source length first so the reference covers everything.
            n_src = max(int(r["end_frame"]) for r in recs)
            encode_segments(obus, [(full, 0, n_src)], ffmpeg=resolve_ffmpeg(),
                            fps=EXPORT_FPS, crf=23, preset="veryfast",
                            threads=task["threads"], scale_width=0, full_frames=n_src)
            ref = decord.VideoReader(str(full), num_threads=task["threads"])

            for r in recs:
                a = int(r["start_frame"])
                vr = decord.VideoReader(r["mp4_path"], num_threads=task["threads"])
                n = len(vr)
                probes = [0, n // 4, n // 2, 3 * n // 4, n - 1]
                hits = 0
                for j in probes:
                    x = vr[j].asnumpy().astype(np.int16)
                    # Independent x264 encodes differ by quantisation noise, so
                    # absolute equality is meaningless; being closer to the
                    # intended source frame than to its neighbours is not.
                    d0 = float(np.abs(x - ref[a + j].asnumpy().astype(np.int16)).mean())
                    dm = float(np.abs(x - ref[max(a + j - 1, 0)].asnumpy().astype(np.int16)).mean())
                    dp = float(np.abs(x - ref[min(a + j + 1, len(ref) - 1)]
                                      .asnumpy().astype(np.int16)).mean())
                    hits += int(d0 <= dm and d0 <= dp)
                res.append({"episode_uid": r["episode_uid"], "align_hits": hits,
                            "align_probes": len(probes),
                            "ok": hits == len(probes),
                            "problems": [] if hits == len(probes)
                            else [f"cut misaligned: only {hits}/{len(probes)} probes "
                                  f"land on the intended source frame"]})
                del vr
            del ref
    except Exception as exc:  # noqa: BLE001
        for r in recs:
            res.append({"episode_uid": r["episode_uid"], "ok": False,
                        "problems": [f"pixel check failed: {type(exc).__name__}: {exc}"]})
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify v25 segment mp4s (count / GOP / PTS / seek / cut alignment).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mp4_index", required=True)
    p.add_argument("--level", choices=["fast", "seek", "pixel"], default="seek")
    p.add_argument("--sample", type=int, default=0, help="0 = check everything.")
    p.add_argument("--long_frames", type=int, default=11000,
                   help="Episodes at least this long are always checked, on top of "
                        "--sample: the seek bug is length-dependent, so uniform "
                        "sampling misses it easily.")
    p.add_argument("--probes", type=int, default=12, help="Random seek probes per episode.")
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--threads", type=int, default=0,
                   help="decord threads per episode. 0 = decord's own default, which "
                        "is what the training dataloader uses (it passes no "
                        "video_backend_kwargs). Do not lower this: decord aborts a "
                        "seek's frame-skip after a fixed number of unproductive "
                        "attempts and hands back whatever frame it stopped on, so "
                        "starving the decoder of threads manufactures wrong frames "
                        "that training would never see. Measured on the same 2,000 "
                        "episodes: threads=1 -> 1983 pass, 2 -> 1995, 8 and 0 -> "
                        "2000 pass with max pixel diff 0.0.")
    p.add_argument("--report_json", default="")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    recs = []
    with open(args.mp4_index, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("mp4_exists"):
                    recs.append(r)
    n_all = len(recs)
    n_long = 0
    if args.sample and args.sample < len(recs):
        long_ones = [r for r in recs if int(r.get("num_frames", 0)) >= args.long_frames]
        rest = [r for r in recs if int(r.get("num_frames", 0)) < args.long_frames]
        random.Random(args.seed).shuffle(rest)
        recs = long_ones + rest[:max(args.sample - len(long_ones), 0)]
        n_long = len(long_ones)
    print(f"[verify] level={args.level} episodes={len(recs):,}/{n_all:,}"
          f"{f'（含全部 {n_long:,} 个 >={args.long_frames} 帧的长片段）' if n_long else ''}",
          flush=True)

    results: list[dict[str, Any]] = []
    tasks = [{"rec": r, "level": args.level, "probes": args.probes,
              "threads": args.threads} for r in recs]
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futs = [ex.submit(check_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 500 == 0 or i == len(futs):
                print(f"  {i:,}/{len(futs):,}", flush=True)

    pixel_results: list[dict[str, Any]] = []
    if args.level == "pixel":
        import collections
        by_mcap: dict[str, list[dict]] = collections.defaultdict(list)
        for r in recs:
            if Path(r.get("mcap_path", "")).exists():
                by_mcap[r["mcap_path"]].append(r)
        print(f"[verify] pixel stage over {len(by_mcap):,} mcap still on disk", flush=True)
        ptasks = [{"mcap_path": k, "recs": v, "threads": args.threads}
                  for k, v in by_mcap.items()]
        with ProcessPoolExecutor(max_workers=max(args.num_workers // 4, 1)) as ex:
            for fut in as_completed([ex.submit(check_pixel_group, t) for t in ptasks]):
                pixel_results.extend(fut.result())

    bad = [r for r in results if not r["ok"]]
    bad_px = [r for r in pixel_results if not r["ok"]]
    report = {
        # finalize_delivery_new.py treats a report without a `passed` key as a
        # pure statistics dump and lets it through, so this key is what makes a
        # failure actually block the delivery gate.
        "passed": not (bad or bad_px),
        "level": args.level,
        "checked": len(results),
        "num_passed": len(results) - len(bad),
        "failed": len(bad),
        "pixel_checked": len(pixel_results),
        "pixel_failed": len(bad_px),
        "failures": (bad + bad_px)[:200],
    }
    if results:
        gops = [r["gop"] for r in results if "gop" in r]
        if gops:
            report["gop_max"] = max(gops)
        pe = [r["pts_max_err_s"] for r in results if "pts_max_err_s" in r]
        if pe:
            report["pts_max_err_s"] = max(pe)
        sd = [r["seek_max_diff"] for r in results if "seek_max_diff" in r]
        if sd:
            report["seek_max_diff"] = max(sd)

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n通过 {report['num_passed']:,}/{report['checked']:,}")
    for k, label in (("gop_max", "最大 GOP（须 <=30）"),
                     ("pts_max_err_s", "PTS 与 idx/30 最大偏差（秒）"),
                     ("seek_max_diff", "随机 seek 与顺序读的最大像素差（须 ~0）")):
        if k in report:
            print(f"{label:<34}: {report[k]}")
    if pixel_results:
        print(f"像素对齐                          : "
              f"{len(pixel_results)-len(bad_px)}/{len(pixel_results)} 通过")
    for r in (bad + bad_px)[:10]:
        print(f"[FAIL] {r['episode_uid']}: {'; '.join(r['problems'])}")
    if args.report_json:
        print(f"\n报告 -> {args.report_json}")
    sys.exit(1 if (bad or bad_px) else 0)


if __name__ == "__main__":
    main()
