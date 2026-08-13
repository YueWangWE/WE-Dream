#!/usr/bin/env python3
"""Re-encode long episode videos with a small GOP so decord can seek them.

These datasets were produced before the converters used `-g 30`, so their videos carry x264's default keyint=250. On long episodes that
makes decord exhaust its skip-retry budget mid-seek and return a frame from the
wrong position without raising, quietly feeding mislabeled observations to
training. Re-encoding with a small GOP is the fix that commit applies to newly
converted data; this applies it to data already on disk.

Encoding goes through PyAV's bundled libx264 (no external ffmpeg needed) and only
changes the keyframe layout. Every rewrite must clear four gates before it is
allowed to replace the original:

  * identical decoded frame count
  * identical presentation timestamps, to the microsecond -- the dataloader maps
    parquet timestamps onto frames with argmin, so any drift here silently
    reindexes the whole episode
  * identical resolution
  * resulting GOP at or below the target

Output is staged in a sibling temp file and swapped in atomically, so an aborted
run leaves originals untouched. Videos already encoded with a small GOP are
detected and skipped, making the script resumable. Symlinked videos are refused
outright, since rewriting one would corrupt the shared source corpus.

Usage:
  python reencode_long_videos.py <dataset_root> [--min-frames N] [--gop N]
                                 [--jobs N] [--limit N] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

TS_TOLERANCE_S = 1e-6


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("--video-key", default="observation.images.front")
    ap.add_argument("--min-frames", type=int, default=3000)
    ap.add_argument("--gop", type=int, default=30)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--threads", type=int, default=2, help="encoder threads per job")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", default=None)
    return ap.parse_args()


def packet_timeline(path: str) -> tuple[list[float], int, int, int]:
    """Demux-only pass: packet timestamps in seconds, geometry and max GOP.

    Cheap because nothing is decoded, yet enough to compare timing exactly.
    """
    import av

    with av.open(path) as c:
        s = c.streams.video[0]
        tb = s.time_base
        w, h = s.codec_context.width, s.codec_context.height
        ts: list[float] = []
        kf: list[int] = []
        for i, p in enumerate(c.demux(s)):
            if p.pts is not None:
                ts.append(float(p.pts * tb))
            if p.is_keyframe:
                kf.append(i)
        gaps = [b - a for a, b in zip(kf, kf[1:])]
        gop = max(gaps) if gaps else 0
    ts.sort()
    return ts, w, h, gop


def decoded_frame_count(path: str) -> int:
    """Exact count via full decode; header values can be missing or stale."""
    import av

    n = 0
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for _ in c.decode(s):
            n += 1
    return n


def transcode(src: str, dst: str, gop: int, crf: int, preset: str, threads: int) -> int:
    """Re-encode src to dst, preserving frame timing. Returns frames written."""
    import av

    with av.open(src) as inp, av.open(dst, "w", format="mp4") as out:
        istream = inp.streams.video[0]
        istream.thread_type = "AUTO"
        cc = istream.codec_context

        ostream = out.add_stream("libx264", rate=istream.average_rate)
        ostream.width = cc.width
        ostream.height = cc.height
        ostream.pix_fmt = "yuv420p"
        ostream.time_base = istream.time_base
        ostream.codec_context.gop_size = gop
        ostream.codec_context.thread_count = threads
        ostream.codec_context.options = {
            "crf": str(crf),
            "preset": preset,
            # Pin the GOP: without this x264 may still insert scene-cut keyframes
            # far apart, and open GOP complicates decoder seeking.
            "keyint": str(gop),
            "min-keyint": str(gop),
            "scenecut": "0",
            "open_gop": "0",
        }

        n = 0
        for frame in inp.decode(istream):
            # Carry the source timestamp through untouched.
            frame.pts = frame.pts
            frame.time_base = istream.time_base
            for pkt in ostream.encode(frame):
                out.mux(pkt)
            n += 1
        for pkt in ostream.encode():
            out.mux(pkt)
    return n


def fix_one(task: tuple[int, str, int, int, str, int]) -> dict:
    ep, path, gop, crf, preset, threads = task
    res: dict = {"episode": ep, "status": "", "detail": ""}
    tmp = None
    try:
        src_ts, sw, sh, src_gop = packet_timeline(path)
        if src_gop and src_gop <= gop:
            return {**res, "status": "skipped", "detail": f"gop already {src_gop}"}

        src_frames = decoded_frame_count(path)

        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".reenc_", suffix=".mp4")
        os.close(fd)

        written = transcode(path, tmp, gop, crf, preset, threads)
        if written != src_frames:
            return {**res, "status": "failed",
                    "detail": f"encoder consumed {written} of {src_frames} frames"}

        dst_frames = decoded_frame_count(tmp)
        if dst_frames != src_frames:
            return {**res, "status": "failed",
                    "detail": f"frame count {src_frames} -> {dst_frames}"}

        dst_ts, dw, dh, dst_gop = packet_timeline(tmp)
        if (dw, dh) != (sw, sh):
            return {**res, "status": "failed", "detail": f"{sw}x{sh} -> {dw}x{dh}"}
        if dst_gop > gop:
            return {**res, "status": "failed", "detail": f"gop still {dst_gop}"}
        if len(dst_ts) != len(src_ts):
            return {**res, "status": "failed",
                    "detail": f"timestamp count {len(src_ts)} -> {len(dst_ts)}"}
        drift = max((abs(a - b) for a, b in zip(src_ts, dst_ts)), default=0.0)
        if drift > TS_TOLERANCE_S:
            return {**res, "status": "failed", "detail": f"timestamp drift {drift:.9f}s"}

        os.replace(tmp, path)
        tmp = None
        return {**res, "status": "fixed",
                "detail": f"frames={src_frames} gop {src_gop}->{dst_gop} drift={drift:.2e}s"}
    except Exception as e:  # noqa: BLE001
        return {**res, "status": "failed", "detail": f"{type(e).__name__}: {e}"}
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root)
    info = json.loads((root / "meta/info.json").read_text())
    ch = info["chunks_size"]
    tpl = info["video_path"]

    eps = []
    with (root / "meta/episodes.jsonl").open() as fh:
        for line in fh:
            d = json.loads(line)
            if d["length"] > args.min_frames:
                eps.append((d["episode_index"], d["length"]))
    eps.sort(key=lambda x: -x[1])
    if args.limit:
        eps = eps[: args.limit]

    print(f"dataset    : {root.name}")
    print(f"candidates : {len(eps)} episodes longer than {args.min_frames} frames")
    print(f"target     : gop<={args.gop}, crf {args.crf}, preset {args.preset}")

    tasks = []
    for ep, _ in eps:
        p = root / tpl.format(
            episode_chunk=ep // ch, episode_index=ep, video_key=args.video_key
        )
        if p.is_symlink():
            print(f"  refusing symlinked video for episode {ep}")
            continue
        if not p.is_file():
            print(f"  missing video for episode {ep}")
            continue
        tasks.append((ep, str(p), args.gop, args.crf, args.preset, args.threads))

    print(f"to process : {len(tasks)}")
    if args.dry_run or not tasks:
        return

    counts = {"fixed": 0, "skipped": 0, "failed": 0}
    failures: list[str] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(fix_one, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            counts[r["status"]] += 1
            if r["status"] == "failed":
                failures.append(f"episode {r['episode']}: {r['detail']}")
                print(f"  FAIL ep={r['episode']}: {r['detail']}", flush=True)
            if done % 20 == 0 or done == len(tasks):
                print(
                    f"  {done}/{len(tasks)}  fixed={counts['fixed']} "
                    f"skipped={counts['skipped']} failed={counts['failed']}",
                    flush=True,
                )

    print(f"\nfixed   : {counts['fixed']}")
    print(f"skipped : {counts['skipped']}")
    print(f"failed  : {counts['failed']}")
    if args.report and failures:
        Path(args.report).write_text("\n".join(failures) + "\n")
        print(f"report -> {args.report}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
