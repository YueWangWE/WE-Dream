#!/usr/bin/env python3
"""Export per-episode MP4 videos from WorldEngine mcap files.

Each mcap stores its egocentric video as per-frame **AV1** payloads inside
``foxglove.CompressedVideo`` messages. Concatenating the per-frame payloads in
log_time order yields an AV1 low-overhead OBU bitstream, which ffmpeg remuxes
into an MP4 without re-encoding (``-c copy``, lossless + fast). Optionally
re-encode to H.264 for maximum decoder compatibility.

This produces both the ``<output_dir>/<uid>.mp4`` files and an
EgoDex-compatible mp4 index JSONL (``episode_uid``, ``mp4_path``, ``mp4_exists``,
``num_frames``, ``has_front_camera``, ``task_text``, ...) consumed by the latent
extractor and the LeRobot converter.

Example (sequential):
    python scripts/data/export_worldengine_videos.py \
      --index_jsonl data/worldengine/index/worldengine_index.jsonl \
      --output_dir data/worldengine/videos_down_lview \
      --output_index_jsonl data/worldengine/index/worldengine_index_mp4.jsonl \
      --video_topic /image/camera/down/lview/image \
      --codec h264 --num_workers 8 --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import worldengine_mcap_utils as wu


def _resolve_ffmpeg(explicit: str = "") -> str:
    """Find an ffmpeg binary usable on this node.

    Priority: explicit --ffmpeg > $FFMPEG > ffmpeg on PATH > imageio_ffmpeg's
    bundled static binary (lives on the shared filesystem, works on every node
    even when /usr/bin/ffmpeg is missing). The bundled build has the ``obu``
    demuxer + libdav1d (AV1 decode) + libx264 we need.
    """
    for cand in (explicit, os.environ.get("FFMPEG", ""), shutil.which("ffmpeg") or ""):
        if cand and (Path(cand).exists() or shutil.which(cand)):
            return cand
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return "ffmpeg"  # last resort; will raise a clear FileNotFoundError


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export per-episode MP4s from WorldEngine mcap (AV1 OBU remux).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--index_jsonl", required=True, help="WorldEngine native index JSONL.")
    p.add_argument("--output_dir", required=True, help="Directory for <uid>.mp4 files.")
    p.add_argument(
        "--output_index_jsonl", required=True,
        help="Output mp4 index JSONL (consumed by latent extractor + LeRobot convert).",
    )
    p.add_argument("--video_topic", default=wu.DEFAULT_VIDEO_TOPIC, help="Video topic to export.")
    p.add_argument("--fps", type=float, default=30.0, help="Output fps.")
    p.add_argument(
        "--codec", choices=["copy", "h264"], default="h264",
        help="'h264' re-encodes (default; decodable by OpenCV/decord, required for "
        "downstream LAM extraction + training). 'copy' remuxes AV1 losslessly "
        "(fast, smallest) but OpenCV/decord CANNOT decode AV1 -- only use 'copy' "
        "if your whole stack reads AV1.",
    )
    p.add_argument("--crf", type=int, default=23, help="x264 CRF when --codec h264.")
    p.add_argument(
        "--preset", default="veryfast",
        help="x264 preset (ultrafast/superfast/veryfast/faster/fast/medium/...). "
        "Faster preset = much quicker encode, slightly larger file. Only for --codec h264.",
    )
    p.add_argument(
        "--threads", type=int, default=0,
        help="x264 threads per ffmpeg process (0=auto). With many parallel episodes on a "
        "small node, set a small value (e.g. 2) to avoid oversubscription.",
    )
    p.add_argument(
        "--scale_width", type=int, default=0,
        help="If >0, downscale video to this width (height auto, keeps aspect, even-rounded). "
        "Big speedup + smaller files; LAM/training resize anyway. 0=keep original.",
    )
    p.add_argument(
        "--ffmpeg", default="",
        help="ffmpeg binary path. Default: auto-detect ($FFMPEG > PATH > imageio_ffmpeg "
        "bundled binary). The bundled fallback works on nodes lacking /usr/bin/ffmpeg.",
    )
    p.add_argument("--min_frames", type=int, default=50, help="Skip episodes shorter than this.")
    p.add_argument("--shard_idx", type=int, default=0, help="This worker's shard index.")
    p.add_argument("--num_shards", type=int, default=1, help="Total number of shards.")
    p.add_argument("--num_workers", type=int, default=0, help="Parallel episodes (0=serial).")
    p.add_argument("--resume", action="store_true", help="Skip episodes whose mp4 already exists.")
    return p.parse_args()


def _stable_shard_id(uid: str, num_shards: int) -> int:
    return int(hashlib.md5(uid.encode("utf-8")).hexdigest(), 16) % num_shards


def _ffmpeg_obu_to_mp4(
    obu_bytes: bytes, out_path: Path, fps: float, codec: str, crf: int,
    preset: str = "veryfast", threads: int = 0, scale_width: int = 0,
    ffmpeg: str = "ffmpeg",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    vf: list[str] = []
    if codec == "copy":
        vargs = ["-c", "copy"]
    else:
        vargs = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", preset, "-crf", str(crf)]
        if threads and threads > 0:
            vargs += ["-threads", str(threads)]
        if scale_width and scale_width > 0:
            # -2 keeps aspect ratio and rounds height to an even number (required by yuv420p).
            vf = ["-vf", f"scale={scale_width}:-2"]
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "obu", "-r", f"{fps}", "-i", "pipe:0",
        *vf, *vargs, "-f", "mp4", str(tmp),
    ]
    proc = subprocess.run(cmd, input=obu_bytes, capture_output=True)
    if proc.returncode != 0:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.decode(errors='replace')[:500]}")
    os.replace(tmp, out_path)


def _export_one(task: dict[str, Any]) -> dict[str, Any]:
    rec = task["rec"]
    out_dir = Path(task["output_dir"])
    video_topic = task["video_topic"]
    fps = task["fps"]
    codec = task["codec"]
    crf = task["crf"]
    preset = task["preset"]
    threads = task["threads"]
    scale_width = task["scale_width"]
    ffmpeg = task["ffmpeg"]
    resume = task["resume"]

    uid = rec["episode_uid"]
    out_path = out_dir / f"{uid}.mp4"
    n_expected = int(rec.get("num_frames", 0))

    base = {
        "episode_uid": uid,
        "mcap_path": rec.get("mcap_path", ""),
        "mp4_path": str(out_path),
        "video_topic": video_topic,
        "embodiment": rec.get("embodiment", wu.EMBODIMENT),
        "task_text": rec.get("task_text", ""),
        "device_type": rec.get("device_type", ""),
        "image_width": rec.get("image_width", -1),
        "image_height": rec.get("image_height", -1),
        "has_front_camera": True,
    }

    if resume and out_path.exists() and out_path.stat().st_size > 0:
        base.update({"num_frames": n_expected, "mp4_exists": True, "skipped": True, "error": ""})
        return base

    try:
        obus = wu.read_video_obus(rec["mcap_path"], video_topic=video_topic)
        n = len(obus)
        if n == 0:
            raise RuntimeError("no video frames")
        _ffmpeg_obu_to_mp4(b"".join(obus), out_path, fps, codec, crf,
                           preset=preset, threads=threads, scale_width=scale_width,
                           ffmpeg=ffmpeg)
        base.update({"num_frames": n, "mp4_exists": True, "skipped": False, "error": ""})
    except Exception as exc:  # noqa: BLE001
        base.update({"num_frames": -1, "mp4_exists": False, "skipped": False,
                     "error": f"{type(exc).__name__}: {exc}"})
    return base


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    with open(args.index_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            if int(rec.get("num_frames", -1)) < args.min_frames:
                continue
            if not rec.get("has_front_camera", False):
                continue
            records.append(rec)

    mine = [r for r in records
            if _stable_shard_id(r["episode_uid"], args.num_shards) == args.shard_idx]
    print(f"[export shard {args.shard_idx}/{args.num_shards}] total={len(records)} mine={len(mine)} "
          f"codec={args.codec}", flush=True)

    ffmpeg_bin = _resolve_ffmpeg(args.ffmpeg)
    print(f"[ffmpeg] using: {ffmpeg_bin}", flush=True)

    tasks = [{
        "rec": r, "output_dir": str(out_dir), "video_topic": args.video_topic,
        "fps": float(args.fps), "codec": args.codec, "crf": int(args.crf),
        "preset": str(args.preset), "threads": int(args.threads),
        "scale_width": int(args.scale_width), "ffmpeg": ffmpeg_bin,
        "resume": bool(args.resume),
    } for r in mine]

    results: list[dict[str, Any]] = []
    t0 = time.time()
    if int(args.num_workers) > 0 and len(tasks) > 1:
        import multiprocessing as mp
        with mp.Pool(min(int(args.num_workers), len(tasks))) as pool:
            for i, res in enumerate(pool.imap_unordered(_export_one, tasks), start=1):
                results.append(res)
                if i % 5 == 0 or i == len(tasks):
                    rate = i / max(time.time() - t0, 1e-6)
                    print(f"[progress] {i}/{len(tasks)} ({rate:.2f} ep/s) last={res['episode_uid'][:24]} "
                          f"{'skip' if res.get('skipped') else 'new'} err={bool(res.get('error'))}", flush=True)
    else:
        for i, task in enumerate(tasks, start=1):
            res = _export_one(task)
            results.append(res)
            rate = i / max(time.time() - t0, 1e-6)
            print(f"[progress] {i}/{len(tasks)} ({rate:.2f} ep/s) last={res['episode_uid'][:24]} "
                  f"{'skip' if res.get('skipped') else 'new'} err={bool(res.get('error'))}", flush=True)

    # Write/merge mp4 index (per-shard file when sharded to avoid write races).
    out_index = Path(args.output_index_jsonl)
    out_index.parent.mkdir(parents=True, exist_ok=True)
    if int(args.num_shards) > 1:
        out_index = out_index.with_suffix(f".shard{args.shard_idx:04d}.jsonl")
    ok = [r for r in results if r.get("mp4_exists")]
    with out_index.open("w", encoding="utf-8") as f:
        for r in ok:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_new = sum(1 for r in results if not r.get("skipped") and r.get("mp4_exists"))
    n_skip = sum(1 for r in results if r.get("skipped"))
    n_err = sum(1 for r in results if r.get("error"))
    for r in results:
        if r.get("error"):
            print(f"[ERROR] {r['episode_uid'][:32]}: {r['error']}", flush=True)
    print(f"[export shard {args.shard_idx}] done: ok={len(ok)} new={n_new} skip={n_skip} err={n_err}")
    print(f"  mp4 index -> {out_index}")
    if int(args.num_shards) > 1:
        print("  NOTE: multi-shard wrote per-shard index files; concatenate *.shardNNNN.jsonl when all done.")


if __name__ == "__main__":
    main()
