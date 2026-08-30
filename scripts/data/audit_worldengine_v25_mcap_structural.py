#!/usr/bin/env python3
"""Check the numbers Step 2 recorded per mcap against the mcap itself.

The index's num_frames, native_fps and resolution were all written by reading
the same files this script re-reads, so the point is not to recompute them the
same way. Two of them were derived from the *summary* section and are re-derived
here from the message payloads, which is a different source of truth inside the
file:

* frame count: the summary's per-channel counter vs. an actual walk of the
  messages. A truncated or re-chunked file can disagree.
* fps: recorded as a summary-wide span; recomputed here from the video topic's
  own log_times, together with the inter-frame jitter that decides whether
  "30.006 Hz" means constant-rate or merely 30.006 on average. Variable rate
  would break the fixed idx/30 timestamp the dataloader relies on.

Also checked: every video topic in the file carries the same frame count (so
picking vst/lview cannot silently pick a shorter stream), and the segment bounds
in the index fit inside the real frame count.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from mcap.reader import make_reader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from worldengine_mcap_utils_new_new import (  # noqa: E402
    FPS_TOLERANCE,
    KNOWN_FPS,
    VIDEO_TOPIC,
    probe_mcap,
)


def parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Re-derive per-mcap frame count / fps from message payloads.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mcap_root", required=True)
    p.add_argument("--selection_json", required=True)
    return p.parse_args()


_args = parse_args()
ROOT = Path(_args.mcap_root)
SEL = json.load(open(_args.selection_json))
fail: list[str] = []

for m in SEL:
    p = ROOT / m["oss_key"]
    print(f"\n{'=' * 72}")
    print(f"{m['stem']}   {m['nseg']} 段")
    print(f"{'=' * 72}", flush=True)

    pr = probe_mcap(p)
    print(f"  summary: 帧数 {pr.num_frames:,}  fps {pr.fps}  "
          f"时长 {pr.duration_s}s  fps 在已知簇内 {pr.fps_known}")
    print(f"  视频 topic ({len(pr.video_topics)} 个): {pr.video_topics}")
    print(f"  各视频流帧数一致 {pr.all_video_same_count}   "
          f"主 topic 存在 {pr.has_primary}")
    if pr.error:
        fail.append(f"{m['stem']}: probe 报错 {pr.error}")
    if not pr.has_primary:
        fail.append(f"{m['stem']}: 缺主 topic")
    if not pr.all_video_same_count:
        fail.append(f"{m['stem']}: 各视频流帧数不一致")
    if not pr.fps_known:
        fail.append(f"{m['stem']}: fps {pr.fps} 不属于已知的两簇")

    # per-topic counts and the video topic's own timestamps
    counts: dict[str, int] = {}
    ts: list[int] = []
    with p.open("rb") as f:
        reader = make_reader(f)
        for _s, ch, msg in reader.iter_messages():
            counts[ch.topic] = counts.get(ch.topic, 0) + 1
            if ch.topic == VIDEO_TOPIC:
                ts.append(msg.log_time)
    walked = counts.get(VIDEO_TOPIC, 0)
    print(f"  实走消息计数 主topic {walked:,}   "
          f"与 summary 一致 {walked == pr.num_frames}")
    if walked != pr.num_frames:
        fail.append(f"{m['stem']}: 实走帧数 {walked} != summary {pr.num_frames}")

    ts.sort()
    d = np.diff(np.asarray(ts, dtype=np.float64)) / 1e6  # ms
    span = (ts[-1] - ts[0]) / 1e9
    fps_exact = (len(ts) - 1) / span
    print(f"  逐帧重算 fps {fps_exact:.4f}   索引记录 {m['native_fps']}   "
          f"差 {abs(fps_exact - m['native_fps']):.4f}")
    print(f"  帧间隔 ms: 均值 {d.mean():.3f}  标准差 {d.std():.3f}  "
          f"min {d.min():.3f}  max {d.max():.3f}")
    big = int((np.abs(d - d.mean()) > 5).sum())
    print(f"  间隔偏离均值 >5ms 的帧数 {big}   ({big / len(d):.4%})   "
          f"<- 大量偏离意味着变帧率")
    if abs(fps_exact - m["native_fps"]) > 0.01:
        fail.append(f"{m['stem']}: 逐帧 fps 与索引记录相差 "
                    f"{abs(fps_exact - m['native_fps']):.4f}")
    if not any(abs(fps_exact - k) <= FPS_TOLERANCE for k in KNOWN_FPS):
        fail.append(f"{m['stem']}: 逐帧 fps {fps_exact:.4f} 不属于已知两簇")

    mx = max(s["end_frame"] for s in m["segments"])
    print(f"  索引最大 end_frame {mx:,} <= 实际帧数 {walked:,}  {mx <= walked}")
    if mx > walked:
        fail.append(f"{m['stem']}: end_frame 越界")

    tot = sum(s["num_frames"] for s in m["segments"])
    print(f"  段帧数合计 {tot:,} / 源 {walked:,} = 利用率 {tot / walked:.1%}")

print(f"\n{'=' * 72}")
if fail:
    print("[FAIL]")
    for x in fail:
        print(f"  - {x}")
    sys.exit(1)
print("[PASS] 7 个源 mcap 的帧数、逐帧帧率、流一致性、区间边界全部与索引吻合")
