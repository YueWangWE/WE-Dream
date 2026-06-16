#!/usr/bin/env python3
"""Extract 48-D hand-pose actions from WorldEngine (Safari "Ara") mcap episodes.

WorldEngine stores 21 named 3D hand keypoints per hand in the **pelvis** frame.
This script transforms them to the **down/lview camera frame** using that
camera's per-frame extrinsics (pelvis acts as the "world" frame), matching the
EgoDex/EgoVerse 48-D convention. Projecting these into the down/lview video with
its rectified pinhole intrinsics reproduces the vendor's own 2D annotations to
0 px (see worldengine_mcap_utils for the data-source decisions).

For each frame, outputs a 48-D vector in the **camera frame**:
  Per hand (24D): wrist_pos(3) + wrist_rot6d(6) + thumb_tip(3) + index_tip(3)
                  + middle_tip(3) + ring_tip(3) + pinky_tip(3)
  Total: left(24) + right(24) = 48D

Wrist orientation is re-derived from the 21 joint positions (unified L/R
convention, matching the Safari-SDK delivery); the mcap's stored MANO quaternion
is not used (the left one is a broken mirror). See ``--{left,right}_wrist_orient``.

Missing / bad frames are zero-filled per hand (in camera frame), detected via:
  - wrist tracker status != ACTIVE or metadata.is_quality_bad (parsed upstream)
  - /plot/optim/root/refs/{l,r}hand .trusted == False (parsed upstream; --no_trusted to skip)
  - per-hand triangulation confidence < --min_confidence
  - post-transform position outlier (|pos| > --outlier_threshold metres)

Output schema: (episode_uid, src_frame_idx, hand_action). Frame count and order
match the exported MP4 (same video-topic log_time timeline).

Wrist rot6d is aligned onto the shared EgoDex/EgoVerse target convention via a
constant local-frame fix (``--{left,right}_wrist_fix``): the RIGHT stored frame is
already on target ("none"); the LEFT recomputed frame gets "lh_target" (X=distal,
Y=palm, Z=ulnar). Verified numerically + via the projection viz.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

import worldengine_mcap_utils as wu

HAND_ACTION_DIM = 48

# --- Wrist local-frame fix (R_FIX), applied as R_wrist_cam @ R_FIX ----------
# Aligns a hand's wrist rot6d onto the shared EgoDex/EgoVerse target convention
# (right: X=proximal, Y=dorsum, Z=radial; left = anatomical mirror: X=distal,
# Y=palm, Z=ulnar). The RIGHT hand's stored quaternion is already in the target
# convention (-> "none"). The LEFT hand, re-derived from joints, comes out as
# X=thumb(radial)/Y=dorsum/Z=proximal, so it needs "lh_target" to remap onto the
# left target convention (X_tgt=-Z_cur, Y_tgt=-Y_cur, Z_tgt=-X_cur; 180deg about
# (1,0,-1)/sqrt2, det +1). Verified numerically (dot(col, anatomical)=±1.00) and
# via the projection viz.
_RFIX_PRESETS: dict[str, np.ndarray] = {
    "none": np.eye(3),
    "lh_target": np.array([[0.0, 0.0, -1.0],
                           [0.0, -1.0, 0.0],
                           [-1.0, 0.0, 0.0]]),
}


def _extract_one_hand(
    wrist_pos_world: np.ndarray,   # (N, 3)
    wrist_R_world: np.ndarray,     # (N, 3, 3)
    fingertips_world: np.ndarray,  # (N, 5, 3)
    valid: np.ndarray,             # (N,) bool
    conf: np.ndarray,              # (N,)
    R_w2c: np.ndarray,             # (N, 3, 3)
    t_w2c: np.ndarray,             # (N, 3)
    min_confidence: float,
    outlier_threshold: float,
    r_fix: np.ndarray | None = None,   # (3, 3) local wrist-frame fix
) -> np.ndarray:
    """Return (N, 24) float32 hand action in camera frame; missing frames zeroed."""
    n = wrist_pos_world.shape[0]
    result = np.zeros((n, 24), dtype=np.float32)

    good = valid & (conf >= min_confidence)
    idx = np.where(good)[0]
    if len(idx) == 0:
        return result

    R_v = R_w2c[idx]
    t_v = t_w2c[idx]

    wrist_pos = np.einsum("nij,nj->ni", R_v, wrist_pos_world[idx]) + t_v
    R_wrist_cam = np.einsum("nij,njk->nik", R_v, wrist_R_world[idx])
    if r_fix is not None:
        R_wrist_cam = np.einsum("nij,jk->nik", R_wrist_cam, r_fix)
    wrist_rot6d = wu.rotmat_to_rot6d(R_wrist_cam)

    fps_world = fingertips_world[idx]  # (nv, 5, 3)
    fps_cam = np.einsum("nij,nkj->nki", R_v, fps_world) + t_v[:, None, :]

    parts = [
        wrist_pos.astype(np.float32),
        wrist_rot6d.astype(np.float32),
        fps_cam.reshape(len(idx), 15).astype(np.float32),
    ]
    result[idx] = np.concatenate(parts, axis=-1)

    if outlier_threshold > 0:
        pos_dims = list(range(0, 3)) + list(range(9, 24))  # wrist_pos + 5 fingertips
        pos_vals = result[:, pos_dims]
        is_nonzero = np.any(pos_vals != 0, axis=1)
        max_abs = np.max(np.abs(pos_vals), axis=1)
        outlier_mask = is_nonzero & (max_abs > outlier_threshold)
        if np.any(outlier_mask):
            result[outlier_mask] = 0.0

    return result


def extract_hand_action(mcap_path: str, video_topic: str, min_confidence: float,
                        outlier_threshold: float,
                        left_wrist_orient: str = "recompute",
                        right_wrist_orient: str = "stored",
                        use_trusted: bool = True,
                        r_fix_left: np.ndarray | None = None,
                        r_fix_right: np.ndarray | None = None,
                        ) -> tuple[np.ndarray | None, str]:
    """Extract (N, 48) float32 hand action for one mcap, or (None, reason)."""
    data = wu.read_hand_episode(
        mcap_path, video_topic=video_topic,
        left_wrist_orient=left_wrist_orient, right_wrist_orient=right_wrist_orient,
        use_trusted=use_trusted,
    )
    if data is None:
        return None, "missing video/camera-pose topics"
    n = data["num_frames"]
    if n <= 0:
        return None, "no frames"

    R_w2c = data["R_w2c"]
    t_w2c = data["t_w2c"]

    left = _extract_one_hand(
        data["left"]["wrist_pos"], data["left"]["wrist_R_world"],
        data["left"]["fingertips"], data["left"]["valid"], data["conf_left"],
        R_w2c, t_w2c, min_confidence, outlier_threshold, r_fix_left,
    )
    right = _extract_one_hand(
        data["right"]["wrist_pos"], data["right"]["wrist_R_world"],
        data["right"]["fingertips"], data["right"]["valid"], data["conf_right"],
        R_w2c, t_w2c, min_confidence, outlier_threshold, r_fix_right,
    )
    action = np.concatenate([left, right], axis=-1)  # (N, 48)
    assert action.shape == (n, HAND_ACTION_DIM), f"unexpected shape {action.shape}"
    return action, ""


def _stable_shard_id(uid: str, num_shards: int) -> int:
    return int(hashlib.md5(uid.encode("utf-8")).hexdigest(), 16) % num_shards


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract 48-D hand actions from WorldEngine mcap episodes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--index_jsonl", required=True, help="WorldEngine native index JSONL.")
    p.add_argument("--output_dir", default="data/worldengine/manifests/hand_action_shards",
                   help="Output directory for shard parquets.")
    p.add_argument("--video_topic", default=wu.DEFAULT_VIDEO_TOPIC,
                   help="Video topic defining the frame timeline (must match export).")
    p.add_argument("--min_frames", type=int, default=50, help="Skip episodes shorter than this.")
    p.add_argument("--min_confidence", type=float, default=1e-6,
                   help="Zero-fill a hand on frames with confidence below this (default drops conf==0).")
    p.add_argument("--outlier_threshold", type=float, default=2.0,
                   help="Zero-fill a hand whose camera-frame |position| exceeds this (metres). <=0 disables.")
    p.add_argument("--left_wrist_orient", choices=["recompute", "stored"], default="recompute",
                   help="LEFT wrist orientation source. 'recompute' (default) re-derives the "
                   "frame from joints (the stored LEFT MANO quaternion is a broken mirror); "
                   "'stored' uses the mcap quaternion.")
    p.add_argument("--right_wrist_orient", choices=["recompute", "stored"], default="stored",
                   help="RIGHT wrist orientation source. 'stored' (default) uses the mcap "
                   "quaternion, which is already in the target convention; 'recompute' re-derives "
                   "from joints.")
    p.add_argument("--no_trusted", action="store_true",
                   help="Ignore the /plot/optim/root/refs/{l,r}hand .trusted flag for bad-frame "
                   "detection (default: untrusted frames are zero-filled per hand).")
    p.add_argument("--left_wrist_fix", choices=list(_RFIX_PRESETS), default="lh_target",
                   help="Local wrist-frame fix for the LEFT hand to align its (recomputed) rot6d "
                   "onto the EgoDex/EgoVerse target convention. Default 'lh_target'.")
    p.add_argument("--right_wrist_fix", choices=list(_RFIX_PRESETS), default="none",
                   help="Local wrist-frame fix for the RIGHT hand (stored is already on target).")
    p.add_argument("--shard_idx", type=int, default=0, help="This worker's shard index.")
    p.add_argument("--num_shards", type=int, default=1, help="Total number of shards.")
    p.add_argument("--resume", action="store_true", help="Skip episodes already in the shard parquet.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_file = out_dir / f"shard_{args.shard_idx:04d}.parquet"
    log_file = out_dir / f"shard_{args.shard_idx:04d}.log"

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
    print(f"[hand shard {args.shard_idx}/{args.num_shards}] total={len(records)} mine={len(mine)}", flush=True)

    done_uids: set[str] = set()
    if args.resume and shard_file.exists():
        try:
            existing = pq.read_table(shard_file, columns=["episode_uid"])
            done_uids = set(existing.column("episode_uid").to_pylist())
            print(f"[resume] loaded {len(done_uids)} done episodes from {shard_file}")
        except Exception as e:  # noqa: BLE001
            print(f"[resume] failed to read existing shard: {e}")

    pq_schema = pa.schema([
        pa.field("episode_uid", pa.string()),
        pa.field("src_frame_idx", pa.int64()),
        pa.field("hand_action", pa.list_(pa.float32())),
    ])

    r_fix_left = _RFIX_PRESETS[args.left_wrist_fix]
    r_fix_right = _RFIX_PRESETS[args.right_wrist_fix]
    print(f"[wrist-orient] left={args.left_wrist_orient} right={args.right_wrist_orient} "
          f"use_trusted={not args.no_trusted} "
          f"left_fix={args.left_wrist_fix} right_fix={args.right_wrist_fix}", flush=True)

    tmp_path = str(shard_file) + ".tmp"
    writer = pq.ParquetWriter(tmp_path, pq_schema)
    total_rows = processed = skipped_resume = skipped_reason = failed = 0
    t0 = time.time()

    for rec in tqdm(mine, desc=f"hand-{args.shard_idx}"):
        ep_uid = rec["episode_uid"]
        if ep_uid in done_uids:
            skipped_resume += 1
            continue
        try:
            action, reason = extract_hand_action(
                rec["mcap_path"], args.video_topic, args.min_confidence, args.outlier_threshold,
                left_wrist_orient=args.left_wrist_orient,
                right_wrist_orient=args.right_wrist_orient,
                use_trusted=not args.no_trusted,
                r_fix_left=r_fix_left, r_fix_right=r_fix_right,
            )
        except Exception as e:  # noqa: BLE001
            failed += 1
            with log_file.open("a") as lf:
                lf.write(f"FAIL {ep_uid}: {e}\n")
            continue
        if action is None:
            skipped_reason += 1
            with log_file.open("a") as lf:
                lf.write(f"SKIP {ep_uid}: {reason}\n")
            continue
        N = action.shape[0]
        table = pa.table({
            "episode_uid": [ep_uid] * N,
            "src_frame_idx": list(range(N)),
            "hand_action": [row.tolist() for row in action],
        }, schema=pq_schema)
        writer.write_table(table)
        total_rows += N
        processed += 1

    writer.close()
    if os.path.exists(tmp_path):
        if args.resume and shard_file.exists():
            existing_table = pq.read_table(shard_file)
            new_table = pq.read_table(tmp_path)
            pq.write_table(pa.concat_tables([existing_table, new_table]), shard_file)
            os.remove(tmp_path)
        else:
            os.replace(tmp_path, shard_file)

    print(f"[hand shard {args.shard_idx}] done: processed={processed} "
          f"skipped_resume={skipped_resume} skipped_reason={skipped_reason} "
          f"failed={failed} rows={total_rows} elapsed={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
