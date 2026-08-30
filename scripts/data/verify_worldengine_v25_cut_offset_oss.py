#!/usr/bin/env python3
"""Pin the absolute frame offset of every exported segment against its source mcap.

This is the one check the whole pipeline cannot do on its own. Every earlier audit
verified structure -- frame counts, index contiguity, latent dimensions, symlink
targets -- and all of those stay green if the exporter silently ignored
``start_frame`` and cut from frame 0 with the right *length*. The pixels would be
from the wrong part of the recording while the caption stayed attached, and
nothing downstream would notice.

Method
------
For each segment, three probe frames j are taken from our mp4 and compared
against source frames ``start_frame + j + d`` for d in [-6, +6]. Correct export
puts the minimum at d = 0. Reporting the whole curve rather than a single
pass/fail matters: it separates "aligned" from "aligned by luck on a static
shot", and it distinguishes an off-by-one from a wholesale offset.

Two details that would otherwise invalidate the comparison:

* Probes are chosen where the footage actually moves. On a static shot every
  neighbouring frame is near-identical, so argmin is noise and a real
  misalignment would hide. Motion is measured first, then the top-3 positions
  are used.
* Both sides are read as ffmpeg ``gray``, i.e. the raw Y plane. Our mp4 is x264
  over the dav1d-decoded yuv420p, so the Y planes are directly comparable;
  going through decord's RGB and a 0.299/0.587/0.114 luma would add a systematic
  bias on top of the (expected) lossy-encode difference.

The distances are therefore small-but-nonzero even when perfectly aligned -- our
mp4 is a re-encode, not a copy. What proves alignment is the *ratio* between
d = 0 and its neighbours, not the absolute value.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import worldengine_mcap_utils as wu  # noqa: E402
from worldengine_mcap_utils_new_new import VIDEO_TOPIC  # noqa: E402


def parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Pin each segment's absolute frame offset against its source mcap.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mcap_root", required=True,
                   help="Root the selection's oss_key values are relative to.")
    p.add_argument("--selection_json", required=True,
                   help="Output of select_worldengine_v25_probe_mcaps.py")
    p.add_argument("--report_json", default="")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    return p.parse_args()


_args = parse_args()
MCAP_ROOT = Path(_args.mcap_root)
SEL = json.load(open(_args.selection_json))
W, H = _args.width, _args.height
FRAME_BYTES = W * H
DELTAS = list(range(-6, 7))
N_PROBE = 3
N_MOTION_CAND = 12

try:
    import imageio_ffmpeg

    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # noqa: BLE001
    FFMPEG = "ffmpeg"


def sel_expr(idxs: list[int]) -> str:
    return "+".join(f"eq(n\\,{i})" for i in idxs)


def grab_from_mp4(path: str, idxs: list[int]) -> dict[int, np.ndarray]:
    """Y plane of the given frame indices. select() emits in increasing n."""
    idxs = sorted(set(idxs))
    cmd = [
        FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", path,
        "-vf", f"select='{sel_expr(idxs)}'",
        "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    got = len(out) // FRAME_BYTES
    if got != len(idxs):
        raise RuntimeError(f"mp4 {path}: asked {len(idxs)} frames, got {got}")
    a = np.frombuffer(out, dtype=np.uint8).reshape(got, H, W)
    return {i: a[k] for k, i in enumerate(idxs)}


def grab_from_obu(blob: bytes | bytearray, idxs: list[int]) -> dict[int, np.ndarray]:
    """Same, straight off the mcap's AV1 stream via the pipeline's own decoder."""
    idxs = sorted(set(idxs))
    cmd = [
        FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-c:v", "libdav1d", "-f", "obu", "-r", "30", "-i", "pipe:0",
        "-vf", f"select='{sel_expr(idxs)}'",
        "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]
    p = subprocess.run(cmd, input=blob, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"dav1d: {p.stderr.decode(errors='replace')[-500:]}")
    got = len(p.stdout) // FRAME_BYTES
    if got != len(idxs):
        raise RuntimeError(f"obu: asked {len(idxs)} frames, got {got}")
    a = np.frombuffer(p.stdout, dtype=np.uint8).reshape(got, H, W)
    return {i: a[k] for k, i in enumerate(idxs)}


def mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


rows = []
fail = []

for mi, m in enumerate(SEL, 1):
    mcap = MCAP_ROOT / m["oss_key"]
    print(f"\n{'=' * 78}")
    print(f"[{mi}/{len(SEL)}] {m['stem']}   {m['nseg']} 段  native_fps={m['native_fps']}")
    print(f"{'=' * 78}", flush=True)

    print("  读 mcap OBU ...", flush=True)
    obus = wu.read_video_obus(str(mcap), video_topic=VIDEO_TOPIC)
    n_total = len(obus)
    # Drained rather than b"".join()-ed: the node caps CPU-only jobs at 16 GiB and
    # the largest of these files is a ~2 GiB payload, which would otherwise be
    # resident twice at once. Reversed first so popping from the tail keeps frame
    # order -- feeding the decoder a reversed stream would make every distance
    # below meaningless while still "working".
    obus.reverse()
    blob = bytearray()
    while obus:
        blob += obus.pop()
    del obus
    print(f"  源流帧数 {n_total:,}   （最大 end_frame "
          f"{max(s['end_frame'] for s in m['segments']):,}）", flush=True)
    if max(s["end_frame"] for s in m["segments"]) > n_total:
        fail.append(f"{m['stem']}: end_frame 超出源流帧数")

    # ---- probe positions: our own mp4, where the footage moves ----
    probes: dict[int, list[int]] = {}
    our: dict[int, dict[int, np.ndarray]] = {}
    for si, s in enumerate(m["segments"]):
        n = s["num_frames"]
        cand = [int(round(k * (n - 2) / (N_MOTION_CAND - 1))) for k in range(N_MOTION_CAND)]
        cand = sorted({max(0, min(n - 2, c)) for c in cand})
        fr = grab_from_mp4(s["mp4_path"], cand + [c + 1 for c in cand])
        motion = sorted(((mad(fr[c], fr[c + 1]), c) for c in cand), reverse=True)
        js = sorted(c for _, c in motion[:N_PROBE])
        probes[si] = js
        our[si] = {j: fr[j] for j in js}
        print(f"    段{si} [{s['start_frame']},{s['end_frame']}) n={n}  "
              f"探测帧 {js}  运动幅度 {[round(motion[k][0], 1) for k in range(N_PROBE)]}",
              flush=True)

    # ---- one decode pass over the source for every index any segment needs ----
    need: set[int] = set()
    for si, s in enumerate(m["segments"]):
        for j in probes[si]:
            for d in DELTAS:
                t = s["start_frame"] + j + d
                if 0 <= t < n_total:
                    need.add(t)
            need.add(j)  # the "start_frame ignored" hypothesis
    print(f"  源流需解码 {len(need)} 个下标 ...", flush=True)
    src = grab_from_obu(blob, sorted(need))
    del blob

    for si, s in enumerate(m["segments"]):
        for j in probes[si]:
            curve = {}
            for d in DELTAS:
                t = s["start_frame"] + j + d
                if t in src:
                    curve[d] = mad(our[si][j], src[t])
            best_d = min(curve, key=curve.get)
            d0 = curve.get(0, float("nan"))
            others = [v for k, v in curve.items() if k != 0]
            margin = (min(others) / d0) if d0 > 0 and others else float("inf")
            bug = mad(our[si][j], src[j]) if j in src else float("nan")
            rows.append({
                "stem": m["stem"], "seg": si, "start": s["start_frame"], "j": j,
                "d0": d0, "best_d": best_d, "margin": margin, "bug": bug,
                "n_seg": m["nseg"],
            })
            flag = "" if best_d == 0 else "   <<<< 未对齐"
            print(f"    段{si} j={j:>6}  d=0 距离 {d0:6.2f}   argmin d={best_d:+d}  "
                  f"次优/最优 {margin:5.2f}x   忽略start假设 {bug:7.2f}{flag}", flush=True)
            if best_d != 0:
                fail.append(f"{m['stem']} 段{si} j={j}: argmin d={best_d} != 0")

print(f"\n\n{'=' * 78}")
print("汇总")
print(f"{'=' * 78}")
n = len(rows)
ok = sum(1 for r in rows if r["best_d"] == 0)
print(f"  探测点总数                 {n}")
print(f"  argmin 落在 d=0             {ok} / {n}")
print(f"  d=0 距离   中位 {np.median([r['d0'] for r in rows]):.2f}  "
      f"max {max(r['d0'] for r in rows):.2f}")
mg = [r["margin"] for r in rows if np.isfinite(r["margin"])]
print(f"  次优/最优 比值  中位 {np.median(mg):.2f}x  min {min(mg):.2f}x   "
      f"(1.0 = 无法区分)")

shifted = [r for r in rows if r["start"] > 0]
print(f"\n  start_frame>0 的探测点     {len(shifted)}   <- 只有这些能证伪「忽略 start_frame」")
if shifted:
    ratio = [r["bug"] / r["d0"] for r in shifted if r["d0"] > 0]
    print(f"  忽略start距离 / 正确距离    中位 {np.median(ratio):.1f}x  "
          f"min {min(ratio):.1f}x")
    print(f"  其中该比值 < 2 的点         {sum(1 for x in ratio if x < 2)}"
          f"   <- 若很多说明画面本身分不开")

if _args.report_json:
    json.dump(rows, open(_args.report_json, "w"), indent=1)
print()
if fail:
    print("[FAIL]")
    for f_ in fail[:20]:
        print(f"  - {f_}")
    sys.exit(1)
print("[PASS] 每个探测点的最小像素距离都恰好落在 d=0：切片的绝对偏移逐帧正确")
