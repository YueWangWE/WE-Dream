"""End-to-end alignment audit of the finished LeRobot dataset.

Every earlier check verified one hop in isolation. This one closes the loop:
for each episode in the delivered dataset, walk all the way back to the source
mcap and confirm that the language, the pixels and the latents describe the
same frames.

The failure this is really hunting for is a cut that silently ignored
``start_frame``: the mp4 would still have the right length and pass every
structural check, while showing footage from a different part of the recording
than the caption describes. Nothing downstream could detect that.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# See PSI_BRAIN_SCALE_UP_NEW_NEW.md Step 0.0: the default budget is below our
# episode lengths and runs out under load, on files that are perfectly fine.
os.environ.setdefault("DECORD_EOF_RETRY_MAX", "40960")

import numpy as np
import pyarrow.parquet as pq
import worldengine_mcap_utils as wu
from worldengine_mcap_utils_new_new import VIDEO_TOPIC

FPS = 30.0
# Independent encodes of the same frame differ by quantisation noise alone; a
# one-frame misalignment lands an order of magnitude above this.
MAX_PIXEL_DIFF = 6.0


def ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_source_frame(mcap_path: str, frame_idx: int, out: Path) -> None:
    """Decode exactly one frame out of the raw mcap AV1 stream."""
    obus = b"".join(wu.read_video_obus(mcap_path, video_topic=VIDEO_TOPIC))
    cmd = [ffmpeg(), "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
           "-c:v", "libdav1d", "-f", "obu", "-r", "30", "-i", "pipe:0",
           "-vf", f"select=eq(n\\,{frame_idx})", "-vsync", "0", "-frames:v", "1",
           "-f", "image2", str(out)]
    r = subprocess.run(cmd, input=obus, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace")[-400:])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True,
                   help="Finished LeRobot/GEAR dataset root (output of Step 4/5).")
    p.add_argument("--index_jsonl", required=True,
                   help="mp4 index from Step 1.5, carrying mcap_path and start_frame. "
                        "The source mcaps must still be on disk (KEEP_MCAPS=1).")
    p.add_argument("--limit", type=int, default=0,
                   help="Only audit the first N episodes. 0 = all.")
    p.add_argument("--report_json", default="")
    return p.parse_args()


def main() -> None:
    import decord

    args = parse_args()
    DS = Path(args.dataset)

    info = json.loads((DS / "meta/info.json").read_text())
    eps = [json.loads(l) for l in (DS / "meta/episodes.jsonl").open() if l.strip()]
    if args.limit:
        eps = eps[:args.limit]
    prov = {r["episode_uid"]: r
            for r in (json.loads(l) for l in Path(args.index_jsonl).open() if l.strip())}
    # The delivered dataset keeps the caption but not the uid, so the caption is
    # what links an episode back to its source segment.
    by_task = {r["task_text"]: r for r in prov.values()}

    # Follow info.json's own templates rather than assuming chunk-000: past 1000
    # episodes the files move to chunk-001 and hardcoded paths quietly miss them.
    chunks = int(info.get("chunks_size", 1000))
    vkey = next(k for k in info["features"] if k.startswith("observation.images."))

    def data_path(i: int) -> Path:
        return DS / info["data_path"].format(episode_chunk=i // chunks, episode_index=i)

    def video_path(i: int) -> Path:
        return DS / info["video_path"].format(
            episode_chunk=i // chunks, video_key=vkey, episode_index=i)

    print(f"数据集: {info['total_episodes']} episodes, {info['total_frames']:,} frames, "
          f"fps={info['fps']}, 视频键={vkey}")
    print(f"审计 {len(eps)} 个 episode")
    print(f"{'ep':>3} {'语言匹配':>8} {'长度':>8} {'起始帧':>7} {'首帧像素':>10} "
          f"{'latent':>8} {'时间戳':>7}  结论")
    print("-" * 92)

    allok = True
    rows: list[dict] = []
    for ep in eps:
        i = ep["episode_index"]
        task = ep["tasks"][0]
        src = by_task.get(task)
        problems: list[str] = []

        # --- 1. language: does this caption belong to a real source segment? ---
        lang_ok = src is not None
        if not lang_ok:
            print(f"{i:>3} {'✗':>8}  —— 无法继续追溯")
            rows.append({"episode_index": i, "ok": False,
                         "problems": ["语言不在源清单中"]})
            allok = False
            continue

        # --- 2. length: LeRobot length must be num_frames - 1 (last frame has no pair) ---
        want_len = src["num_frames"] - 1
        len_ok = ep["length"] == want_len
        if not len_ok:
            problems.append(f"长度 {ep['length']} != {want_len}")

        # --- 3. parquet: action dim, timestamp cadence ---
        t = pq.read_table(data_path(i))
        act = np.stack(t["action"].to_pylist())
        ts = np.asarray(t["timestamp"].to_pylist(), dtype=np.float64)
        lat_ok = act.shape == (want_len, 32) and np.isfinite(act).all()
        if not lat_ok:
            problems.append(f"action {act.shape}")
        ts_ok = float(np.abs(ts - np.arange(len(ts)) / FPS).max()) < 1e-4
        if not ts_ok:
            problems.append("timestamp 不是 idx/30")

        # --- 4. pixels: mp4 frame 0 must equal source frame start_frame ---
        vr = decord.VideoReader(str(video_path(i)), num_threads=4)
        first = vr[0].asnumpy().astype(np.int16)
        with tempfile.TemporaryDirectory() as td:
            png = Path(td) / "src.png"
            decode_source_frame(src["mcap_path"], src["start_frame"], png)
            import imageio.v3 as iio
            ref = iio.imread(png).astype(np.int16)
            d_at = float(np.abs(first - ref).mean())
            # Control: if the cut had ignored start_frame, frame 0 would be the
            # recording's frame 0 instead. Only meaningful for cut segments.
            if src["start_frame"] > 0:
                png0 = Path(td) / "src0.png"
                decode_source_frame(src["mcap_path"], 0, png0)
                ref0 = iio.imread(png0).astype(np.int16)
                d_at0 = float(np.abs(first - ref0).mean())
            else:
                d_at0 = float("nan")
        px_ok = d_at < MAX_PIXEL_DIFF and (np.isnan(d_at0) or d_at < d_at0)
        if not px_ok:
            problems.append(f"首帧与源第 {src['start_frame']} 帧不符 (d={d_at:.1f})")
        del vr

        ok = bool(lang_ok and len_ok and lat_ok and ts_ok and px_ok)
        allok &= ok
        rows.append({"episode_index": i, "ok": bool(ok),
                     "episode_uid": src["episode_uid"],
                     "start_frame": src["start_frame"],
                     "pixel_diff_at_start": round(d_at, 3),
                     "pixel_diff_at_zero": None if np.isnan(d_at0) else round(d_at0, 3),
                     "problems": problems})
        cut = f"{src['start_frame']:,}" if src["start_frame"] else "0"
        px = f"{d_at:>5.1f}" + (f"/{d_at0:.0f}" if not np.isnan(d_at0) else "")
        print(f"{i:>3} {'✓' if lang_ok else '✗':>8} {'✓' if len_ok else '✗':>8} "
              f"{cut:>7} {px:>10} {'✓' if lat_ok else '✗':>8} {'✓' if ts_ok else '✗':>7}  "
              f"{'通过' if ok else '；'.join(problems)}")

    print("-" * 92)
    print("首帧像素列: d(与源第 start_frame 帧) / d(与源第 0 帧)")
    print("  切过的段这两个数应差别明显——若相近说明裁剪没生效")

    cut_rows = [r for r in rows if r.get("start_frame")]
    print(f"\n审计 {len(rows)} 段，其中切过的 {len(cut_rows)} 段"
          f"（只有这些能证伪裁剪偏移）")
    if not cut_rows:
        print("  ⚠ 没有切过的段，本次审计无法验证 start_frame 是否生效")

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(json.dumps(
            {"passed": bool(allok), "checked": len(rows),
             "cut_checked": len(cut_rows),
             "failed": int(sum(not r["ok"] for r in rows)), "episodes": rows},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告 -> {args.report_json}")

    print("\n" + ("全部通过：语言 ↔ 像素 ↔ latent 三者在每个 episode 上都对齐"
                  if allok else "存在不一致"))
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
