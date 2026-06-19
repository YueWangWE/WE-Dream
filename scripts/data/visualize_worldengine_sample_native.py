#!/usr/bin/env python3
"""Overlay WorldEngine 48-D hand actions on the EXPORTED (480p) mp4, straight from
the native pipeline outputs (no LeRobot needed) -- so we can eyeball that the
resolution-downscale path is correct end to end.

Reuses the *exact* projection / drawing / intrinsic-scaling logic from
``visualize_worldengine_hand_actions_on_video.py`` so this is a faithful check of
the production viz, not a reimplementation.

Inputs:
  --native_jsonl  index/native/<shard>.jsonl   (episode_uid -> mcap_path, for intrinsics)
  --hand_parquet  hand/<shard>/shard_0000.parquet (episode_uid, src_frame_idx, hand_action[48])
  --video_dir     videos/                       (<uid>.mp4 exported at SCALE_WIDTH)
  --output_dir    where to write *_hand_viz.mp4 + sample PNG frames
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import worldengine_mcap_utils as wu
import visualize_worldengine_hand_actions_on_video as vz


def load_uid_to_mcap(native_jsonl: str) -> dict[str, str]:
    m: dict[str, str] = {}
    with open(native_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            uid, mcap = r.get("episode_uid"), r.get("mcap_path")
            if uid and mcap:
                m[uid] = mcap
    return m


def viz_episode(uid, actions_by_idx, mcap_path, video_dir, output_dir,
                max_frames, dump_frames):
    vid = Path(video_dir) / f"{uid}.mp4"
    if not vid.exists():
        print(f"  [skip] no mp4: {vid}")
        return None
    intr = wu.read_camera_intrinsics(mcap_path, video_topic=wu.DEFAULT_VIDEO_TOPIC) if Path(mcap_path).exists() else None
    if not intr:
        print(f"  [skip] no intrinsics from {mcap_path}")
        return None
    K = np.array([[intr["fx"], 0, intr["cx"]],
                  [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=np.float64)

    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        print(f"  [skip] cannot open {vid}")
        return None
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # ---- the resolution-scale step under test ----
    intr_w = intr["width"]
    scale = 1.0
    if intr_w > 0 and intr_w != vw:
        scale = vw / intr_w
        K = K.copy()
        K[0, 0] *= scale; K[0, 2] *= scale; K[1, 1] *= scale; K[1, 2] *= scale
    print(f"  {uid[:40]}...: intr {intr_w}x{intr['height']} -> video {vw}x{vh}  scale={scale:.4f}  "
          f"K=[fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}]")

    out_mp4 = Path(output_dir) / f"{uid}_hand_viz_{vw}x{vh}.mp4"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = min(n, max_frames) if max_frames > 0 else n
    dumped = []
    counts = {"left": {}, "right": {}}
    for fi in range(end):
        ret, frame = cap.read()
        if not ret:
            break
        a = actions_by_idx.get(fi)
        if a is None:
            writer.write(frame); continue
        sl = vz.classify_and_draw(frame, a, vz.LEFT_WRIST, vz.LEFT_ROT6D, vz.LEFT_TIPS,
                                  vz.COLOR_LEFT_WRIST, "L", K, "left")
        sr = vz.classify_and_draw(frame, a, vz.RIGHT_WRIST, vz.RIGHT_ROT6D, vz.RIGHT_TIPS,
                                  vz.COLOR_RIGHT_WRIST, "R", K, "right")
        counts["left"][sl] = counts["left"].get(sl, 0) + 1
        counts["right"][sr] = counts["right"].get(sr, 0) + 1
        cv2.putText(frame, f"{vw}x{vh} f={fi}", (12, vh - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
        # dump a few evenly-spaced frames where at least one hand is OK
        if len(dumped) < dump_frames and (sl == "ok" or sr == "ok") and fi % 20 == 0:
            p = Path(output_dir) / f"{uid}_f{fi:04d}.png"
            cv2.imwrite(str(p), frame); dumped.append(str(p))
    cap.release(); writer.release()
    print(f"  [done] {out_mp4.name}  L={counts['left']} R={counts['right']}")
    return {"mp4": str(out_mp4), "pngs": dumped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native_jsonl", required=True)
    ap.add_argument("--hand_parquet", required=True)
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_episodes", type=int, default=2)
    ap.add_argument("--max_frames", type=int, default=200)
    ap.add_argument("--dump_frames", type=int, default=3)
    args = ap.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    uid_to_mcap = load_uid_to_mcap(args.native_jsonl)
    df = pd.read_parquet(args.hand_parquet)
    print(f"hand parquet: {df.shape}  episodes={df['episode_uid'].nunique()}")

    uids = list(dict.fromkeys(df["episode_uid"].tolist()))[: args.num_episodes]
    for uid in uids:
        sub = df[df["episode_uid"] == uid]
        actions_by_idx = {int(r.src_frame_idx): np.asarray(r.hand_action, dtype=np.float32)
                          for r in sub.itertuples()}
        mcap = uid_to_mcap.get(uid, "")
        print(f"Episode {uid[:50]} ({len(actions_by_idx)} frames)")
        viz_episode(uid, actions_by_idx, mcap, args.video_dir, args.output_dir,
                    args.max_frames, args.dump_frames)
    print(f"\nDone -> {args.output_dir}")


if __name__ == "__main__":
    main()
