#!/usr/bin/env python3
"""Export one mp4 per annotated segment from v25 mcaps.

Differs from ``export_worldengine_videos.py`` in one structural way: there, one
mcap produced one mp4; here a mcap produces 1..13 of them, one per VLM-annotated
frame range. The AV1 stream is decoded **once** and fanned out through
per-segment ``trim`` filters in a single ffmpeg invocation, so an 8-segment file
costs one decode rather than eight.

Output is schema-compatible with the old mp4 index, so Step 3 (LAM), Step 3.6
(shuffle), Step 4 (LeRobot) and Step 5 (GEAR) run unchanged.

Correctness properties, all verified on real files before this script was written
(see ``docs/PSI_BRAIN_SCALE_UP_NEW_NEW.md`` §4):

* ``trim=start_frame=a:end_frame=b`` is frame-exact and half-open: output frame
  ``j`` is input frame ``a+j``, verified by pixel-distance alignment against an
  independently exported full-length reference.
* ``setpts=PTS-STARTPTS`` rebases each segment to t=0, and ``-r 30`` stamps
  ``idx/30``, matching the parquet ``timestamp`` column the dataloader compares
  against. This is what makes both frame-rate clusters interchangeable at
  training time.
* ``-g 30`` bounds the GOP. Without it x264 uses keyint=250, and decord exhausts
  its internal seek-retry budget on long clips and *silently returns the wrong
  frame*. 19% of v25 segments are >= 11000 frames, so this is not optional.

Example:
    python scripts/data/export_worldengine_v25_segments.py \
      --segments_jsonl data/worldengine_v25/index/segments_validated.jsonl \
      --mcap_root /mnt/cachefs/.../worldengine-v25 \
      --output_dir data/worldengine_v25/videos_vst_lview \
      --output_index_jsonl data/worldengine_v25/index/mp4_index.jsonl \
      --num_workers 0 --resume
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import worldengine_mcap_utils as wu
from worldengine_mcap_utils_new_new import EMBODIMENT, EXPORT_FPS, VIDEO_TOPIC, mp4_relpath

# One ffmpeg call can only fan out so far before the filter graph and the
# simultaneous x264 encoders become the bottleneck. Above this, split into
# several calls (each still cheaper than decoding per segment).
MAX_OUTPUTS_PER_CALL = 8


def resolve_ffmpeg(explicit: str = "") -> str:
    """Prefer imageio_ffmpeg's bundled 7.x build: ~1.45x faster than distro 4.4.2
    at this transcode, and present on every node via the shared env."""
    for cand in (explicit, os.environ.get("FFMPEG", "")):
        if cand and (Path(cand).exists() or shutil.which(cand)):
            return cand
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:  # noqa: BLE001
        pass
    return shutil.which("ffmpeg") or "ffmpeg"


def mp4_frame_count(path: Path) -> int:
    """Frame count from the mp4 container index (no decode)."""
    try:
        import av
        with av.open(str(path)) as c:
            st = c.streams.video[0]
            if st.frames:
                return int(st.frames)
            return sum(1 for _ in c.demux(st) if _.size)
    except Exception:  # noqa: BLE001
        return -1


def encode_segments(
    obus: bytes, jobs: list[tuple[Path, int, int]], *, ffmpeg: str, fps: float,
    crf: int, preset: str, threads: int, scale_width: int, full_frames: int,
) -> None:
    """Decode the OBU stream once and write every (path, start, end) as its own mp4.

    Writes to a temp file and renames only after all outputs succeed, so an
    interrupted run never leaves a truncated mp4 that ``--resume`` would accept.
    The temp name carries the pid: sharding normally guarantees one writer per
    mcap, but two overlapping jobs (e.g. a smoke run still finishing when the
    full run starts) would otherwise share one ``.tmp`` and corrupt each other's
    output. The final ``os.replace`` is atomic, so the worst case becomes two
    writers producing the same correct file.
    """
    n = len(jobs)
    tag = os.getpid()
    tmps = [p.with_suffix(f"{p.suffix}.{tag}.tmp") for p, _, _ in jobs]
    for t in tmps:
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.exists():
            t.unlink()

    # A single segment spanning the whole file needs no filter graph at all.
    whole = n == 1 and jobs[0][1] == 0 and jobs[0][2] >= full_frames
    filt: list[str] = []
    if not whole:
        parts: list[str] = []
        if n > 1:
            parts.append(f"[0:v]split={n}" + "".join(f"[s{i}]" for i in range(n)) + ";")
        for i, (_p, a, b) in enumerate(jobs):
            src = f"[s{i}]" if n > 1 else "[0:v]"
            chain = f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS"
            if scale_width > 0:
                chain += f",scale={scale_width}:-2"
            parts.append(f"{src}{chain}[o{i}];")
        filt = ["-filter_complex", "".join(parts).rstrip(";")]
    elif scale_width > 0:
        filt = ["-vf", f"scale={scale_width}:-2"]

    dec = ["-c:v", "libdav1d"]
    if threads > 0:
        dec = ["-threads", str(threads)] + dec
    cmd = [ffmpeg, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
           *dec, "-f", "obu", "-r", f"{fps}", "-i", "pipe:0", *filt]
    for i, t in enumerate(tmps):
        if not whole:
            cmd += ["-map", f"[o{i}]"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", preset,
                "-crf", str(crf), "-g", "30", "-r", f"{fps}"]
        if threads > 0:
            cmd += ["-threads", str(threads)]
        cmd += ["-f", "mp4", str(t)]

    proc = subprocess.run(cmd, input=obus, capture_output=True)
    if proc.returncode != 0:
        for t in tmps:
            t.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg {proc.returncode}: "
                           f"{proc.stderr.decode(errors='replace')[-600:]}")
    for t, (p, _a, _b) in zip(tmps, jobs):
        os.replace(t, p)


def export_one_mcap(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Handle every segment of a single mcap. Returns one index record per segment."""
    segs: list[dict] = task["segs"]
    out_dir = Path(task["output_dir"])
    mcap_path = task["mcap_path"]
    verify = task["verify_frames"]
    buckets = task["buckets"]

    def dst(s: dict) -> Path:
        return out_dir / mp4_relpath(s["episode_uid"], buckets)

    def record(s: dict, **extra: Any) -> dict[str, Any]:
        # Keys mirror the old mp4 index exactly so Steps 3-5 need no changes.
        return {
            "episode_uid": s["episode_uid"],
            "mcap_path": mcap_path,
            "mp4_path": str(dst(s)),
            "video_topic": VIDEO_TOPIC,
            "embodiment": EMBODIMENT,
            "task_text": s["task_text"],
            "task_id": "",
            "language_code": "en",
            "device_type": "",
            "image_width": task["out_w"],
            "image_height": task["out_h"],
            "has_front_camera": True,
            # v25-specific provenance, ignored by downstream steps.
            "session": s.get("session", ""),
            "chunk_id": s.get("chunk_id", ""),
            "segment_id": s.get("segment_id", ""),
            "start_frame": s["start_frame"],
            "end_frame": s["end_frame"],
            "native_fps": s.get("native_fps", 0.0),
            "export_fps": EXPORT_FPS,
            **extra,
        }

    pending, done = [], []
    for s in segs:
        p = dst(s)
        if task["resume"] and p.exists() and p.stat().st_size > 0:
            done.append(record(s, num_frames=s["num_frames"], mp4_exists=True,
                               skipped=True, error=""))
        else:
            pending.append(s)
    if not pending:
        return done

    try:
        obus = wu.read_video_obus(mcap_path, video_topic=VIDEO_TOPIC)
        n_total = len(obus)
        if n_total == 0:
            raise RuntimeError("no video frames in mcap")
        # Re-check bounds against the actual stream, not just the index: the
        # index was built from the summary section, this is the payload itself.
        for s in pending:
            if s["end_frame"] > n_total:
                raise RuntimeError(
                    f"segment {s['episode_uid']} ends at {s['end_frame']} "
                    f"but stream has {n_total} frames")
        blob = b"".join(obus)
        del obus

        jobs = [(dst(s), s["start_frame"], s["end_frame"]) for s in pending]
        for i in range(0, len(jobs), MAX_OUTPUTS_PER_CALL):
            encode_segments(
                blob, jobs[i:i + MAX_OUTPUTS_PER_CALL], ffmpeg=task["ffmpeg"],
                fps=EXPORT_FPS, crf=task["crf"], preset=task["preset"],
                threads=task["threads"], scale_width=task["scale_width"],
                full_frames=n_total,
            )
        del blob

        for s in pending:
            p = dst(s)
            want = s["num_frames"]
            got = mp4_frame_count(p) if verify else want
            if verify and got != want:
                p.unlink(missing_ok=True)
                done.append(record(s, num_frames=-1, mp4_exists=False, skipped=False,
                                   error=f"frame count {got} != expected {want}"))
                continue
            done.append(record(s, num_frames=want, mp4_exists=True, skipped=False, error=""))
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        for s in pending:
            done.append(record(s, num_frames=-1, mp4_exists=False, skipped=False, error=msg))

    if task["delete_mcap_after"] and all(r["mp4_exists"] for r in done):
        try:
            os.remove(mcap_path)
        except OSError:
            pass
    return done


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export per-segment mp4s from v25 mcaps (single decode, multi output).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--segments_jsonl", required=True,
                   help="Validated segment manifest from index_worldengine_v25.py.")
    p.add_argument("--mcap_root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--output_index_jsonl", required=True)
    p.add_argument("--crf", type=int, default=23)
    p.add_argument("--preset", default="veryfast")
    p.add_argument("--threads", type=int, default=1,
                   help="Threads per ffmpeg process (decoder and encoder). 1 thread x "
                        "N parallel files beats N threads x 1 file: an uncapped dav1d "
                        "spawns ~ncpu threads per process and oversubscribes the node.")
    p.add_argument("--scale_width", type=int, default=0,
                   help="Downscale to this width (height keeps aspect). 0 = keep 1280x720.")
    p.add_argument("--num_workers", type=int, default=0, help="0 = all cores.")
    p.add_argument("--buckets", type=int, default=256,
                   help="Spread mp4s over this many subdirectories. 1 = flat.")
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--ffmpeg", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no_verify_frames", action="store_true",
                   help="Skip the post-export frame-count check (not recommended).")
    p.add_argument("--delete_mcap_after", action="store_true",
                   help="Delete each mcap once all its segments exported. For the "
                        "streaming pipeline where 163 TiB of source cannot be held at once.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_key: dict[str, list[dict]] = collections.defaultdict(list)
    with open(args.segments_jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                by_key[s["oss_key"]].append(s)

    # Shard by mcap, never by segment: two workers holding the same mcap would
    # each decode the whole AV1 stream to produce different slices of it.
    def shard_of(key: str) -> int:
        return int(hashlib.md5(key.encode()).hexdigest(), 16) % args.num_shards

    mine = {k: v for k, v in by_key.items() if shard_of(k) == args.shard_idx}
    n_seg = sum(len(v) for v in mine.values())
    print(f"[export shard {args.shard_idx}/{args.num_shards}] "
          f"mcap={len(mine):,}/{len(by_key):,} segments={n_seg:,}", flush=True)

    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    print(f"[ffmpeg] {ffmpeg}", flush=True)

    root = Path(args.mcap_root)
    ow, oh = (args.scale_width, int(round(720 * args.scale_width / 1280 / 2) * 2)) \
        if args.scale_width > 0 else (1280, 720)
    tasks = [{
        "segs": sorted(v, key=lambda s: s["start_frame"]),
        "mcap_path": str(root / k),
        "output_dir": str(out_dir),
        "crf": args.crf, "preset": args.preset, "threads": args.threads,
        "scale_width": args.scale_width, "ffmpeg": ffmpeg,
        "resume": args.resume, "verify_frames": not args.no_verify_frames,
        "delete_mcap_after": args.delete_mcap_after,
        "out_w": ow, "out_h": oh, "buckets": args.buckets,
    } for k, v in sorted(mine.items())]

    results: list[dict[str, Any]] = []
    workers = args.num_workers or (os.cpu_count() or 8)
    t0 = time.time()
    if workers > 1 and len(tasks) > 1:
        import multiprocessing as mp
        with mp.Pool(min(workers, len(tasks))) as pool:
            for i, res in enumerate(pool.imap_unordered(export_one_mcap, tasks), 1):
                results.extend(res)
                if i % 50 == 0 or i == len(tasks):
                    el = time.time() - t0
                    eta = (len(tasks) - i) / max(i / el, 1e-9) / 3600
                    print(f"[progress] {i:,}/{len(tasks):,} mcap "
                          f"({i/el:.2f}/s, ETA {eta:.1f}h) segments={len(results):,}", flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            results.extend(export_one_mcap(t))
            if i % 10 == 0 or i == len(tasks):
                print(f"[progress] {i:,}/{len(tasks):,}", flush=True)

    out_index = Path(args.output_index_jsonl)
    out_index.parent.mkdir(parents=True, exist_ok=True)
    if args.num_shards > 1:
        out_index = out_index.with_suffix(f".shard{args.shard_idx:04d}.jsonl")
    ok = [r for r in results if r["mp4_exists"]]
    with out_index.open("w", encoding="utf-8") as f:
        for r in ok:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    errs = [r for r in results if r["error"]]
    if errs:
        ep = out_index.with_name(out_index.stem + "_errors.jsonl")
        with ep.open("w", encoding="utf-8") as f:
            for r in errs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in errs[:10]:
            print(f"[ERROR] {r['episode_uid']}: {r['error']}", flush=True)
        print(f"  ... {len(errs):,} errors -> {ep}")

    n_new = sum(1 for r in results if r["mp4_exists"] and not r["skipped"])
    n_skip = sum(1 for r in results if r["skipped"])
    print(f"\n[done] ok={len(ok):,} new={n_new:,} skip={n_skip:,} err={len(errs):,}")
    print(f"  index -> {out_index}")
    if args.num_shards > 1:
        print("  multi-shard: concatenate *.shardNNNN.jsonl once every shard finishes")


if __name__ == "__main__":
    main()
