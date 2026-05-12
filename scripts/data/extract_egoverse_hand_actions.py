#!/usr/bin/env python3
"""Extract 48-D hand pose actions from EgoVerse zarr episodes.

EgoVerse stores all poses in **SLAM world frame**. This script reads the raw
world-frame data and transforms it to the **head/device frame** using
``obs_head_pose`` (analogous to EgoDex's world-to-camera transform).

For each frame, outputs a 48-D vector in the **head/device frame**:
  Per hand (24D): wrist_pos(3) + wrist_rot6d(6) + thumb_tip(3) + index_tip(3)
                  + middle_tip(3) + ring_tip(3) + pinky_tip(3)
  Total: left(24) + right(24) = 48D

Handles different EgoVerse embodiment types:
  - aria_bimanual, MECKA_BIMANUAL, scale: both hands with keypoints + wrist_pose
  - aria_left_arm: left hand only (right = zeros)
  - aria_right_arm: right hand only (left = zeros)
  - eva_*: SKIPPED (robot arms, different action format)

Output schema: (episode_uid, src_frame_idx, hand_action).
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

HAND_ACTION_DIM = 48
SKIP_EMBODIMENTS = {"eva_bimanual", "eva_right_arm", "eva_left_arm"}
ARIA_EMBODIMENTS = {"aria_bimanual", "aria_left_arm", "aria_right_arm"}

# --- Keypoint landmark fingertip indices ---
# MECKA / Scale / EgoDex use MediaPipe-style 21-keypoint ordering:
#   0=wrist, 1-4=thumb(CMC/MCP/IP/tip), 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky
FINGERTIP_INDICES_MEDIAPIPE = [4, 8, 12, 16, 20]

# Project Aria hand tracking uses a DIFFERENT ordering:
#   0=thumb_tip, 1=index_tip, 2=middle_tip, 3=ring_tip, 4=pinky_tip,
#   5=wrist, 6-7=thumb(intermediate/distal), 8-10=index(prox/inter/distal),
#   11-13=middle, 14-16=ring, 17-19=pinky, 20=palm_center
FINGERTIP_INDICES_ARIA = [0, 1, 2, 3, 4]


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix.

    Args:
        q: (..., 4) quaternions in (qw, qx, qy, qz) order (EgoVerse convention).
    Returns:
        (..., 3, 3) rotation matrices.
    """
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Take first two columns of rotation matrix as 6-D continuous representation.

    Args:
        R: (..., 3, 3) rotation matrices.
    Returns:
        (..., 6) 6-D rotation vectors (Zhou et al., CVPR 2019).
    """
    return np.concatenate([R[..., :3, 0], R[..., :3, 1]], axis=-1)


def _extract_one_hand(
    wrist_pose: np.ndarray | None,
    keypoints: np.ndarray | None,
    num_frames: int,
    R_w2h: np.ndarray,
    t_w2h: np.ndarray,
    fingertip_indices: list[int] | None = None,
    outlier_threshold: float = 2.0,
) -> np.ndarray:
    """Extract 24-D hand action for one hand, transformed to head/device frame.

    Handles two categories of bad frames:

    1. **Missing frames** (zero-filled by upstream zarr conversion):
       - MECKA: all-or-nothing per hand; kp+wp are all zeros when hand is missing.
       - Scale: replaces INVALID_VALUE(1e6) with 0.0 in world frame; keypoints
         are reliably all-zero when missing, but wrist quaternion may contain
         garbage from euler(1e6,1e6,1e6) conversion.
       Detected via all-zero keypoints; output 24D zeros in head frame.

    2. **Anomalous frames** (non-zero but physically impossible positions):
       Some Scale episodes contain tracking errors where world-frame positions
       are extreme (e.g., hundreds of metres from head).  After world→head
       transform, any frame whose position dims exceed ``outlier_threshold``
       (abs) is zeroed out entirely (treated as invalid).

    Args:
        wrist_pose: (N, 7) xyz + quaternion(wxyz) in SLAM world frame, or None.
        keypoints: (N, 63) 21 keypoints × 3D in SLAM world frame, or None.
        num_frames: valid frame count (trim padding).
        R_w2h: (N, 3, 3) world-to-head rotation matrices.
        t_w2h: (N, 3) world-to-head translation vectors.
        fingertip_indices: 5 keypoint indices for [thumb, index, middle, ring, pinky]
            tips.  Defaults to MediaPipe ordering [4,8,12,16,20].
        outlier_threshold: max abs value (metres) for any position dimension in
            head frame.  Frames exceeding this are zeroed.  Set <=0 to disable.
    Returns:
        (num_frames, 24) float32 array in head/device frame.
    """
    if fingertip_indices is None:
        fingertip_indices = FINGERTIP_INDICES_MEDIAPIPE

    if wrist_pose is None and keypoints is None:
        return np.zeros((num_frames, 24), dtype=np.float32)

    # --- Detect zero-filled (missing) frames ---
    # Primary signal: all-zero keypoints (63D).  Reliable for both MECKA and Scale.
    # Fallback: all-zero wrist_pose (7D).  Only needed if kp array is absent.
    if keypoints is not None:
        kp_raw = np.array(keypoints[:num_frames], dtype=np.float64)
        missing = np.all(kp_raw == 0.0, axis=1)  # (N,)
    elif wrist_pose is not None:
        wp_raw = np.array(wrist_pose[:num_frames], dtype=np.float64)
        missing = np.all(wp_raw == 0.0, axis=1)
    else:
        missing = np.ones(num_frames, dtype=bool)

    result = np.zeros((num_frames, 24), dtype=np.float32)
    valid_idx = np.where(~missing)[0]
    if len(valid_idx) == 0:
        return result

    R_v = R_w2h[valid_idx]
    t_v = t_w2h[valid_idx]
    nv = len(valid_idx)
    parts: list[np.ndarray] = []

    if wrist_pose is not None:
        wp = np.array(wrist_pose[:num_frames], dtype=np.float64)[valid_idx]
        wrist_pos_world = wp[:, :3]
        wrist_quat_wxyz = wp[:, 3:7]

        wrist_pos = np.einsum("nij,nj->ni", R_v, wrist_pos_world) + t_v
        R_wrist_world = quat_wxyz_to_rotmat(wrist_quat_wxyz)
        R_wrist_head = np.einsum("nij,njk->nik", R_v, R_wrist_world)
        wrist_rot6d = rotmat_to_rot6d(R_wrist_head).astype(np.float32)

        parts.append(wrist_pos.astype(np.float32))
        parts.append(wrist_rot6d)
    else:
        parts.append(np.zeros((nv, 9), dtype=np.float32))

    if keypoints is not None:
        kp = kp_raw[valid_idx]
        kp_3d = kp.reshape(nv, 21, 3)
        for idx in fingertip_indices:
            fp_world = kp_3d[:, idx, :]
            fp_head = np.einsum("nij,nj->ni", R_v, fp_world) + t_v
            parts.append(fp_head.astype(np.float32))
    else:
        parts.append(np.zeros((nv, 15), dtype=np.float32))

    result[valid_idx] = np.concatenate(parts, axis=-1)

    # --- Outlier detection: zero out frames with physically impossible positions ---
    if outlier_threshold > 0:
        pos_dims = list(range(0, 3)) + list(range(9, 24))  # wrist_pos + 5 fingertips
        pos_vals = result[:, pos_dims]
        is_nonzero = np.any(pos_vals != 0, axis=1)
        max_abs = np.max(np.abs(pos_vals), axis=1)
        outlier_mask = is_nonzero & (max_abs > outlier_threshold)
        n_outlier = int(np.sum(outlier_mask))
        if n_outlier > 0:
            result[outlier_mask] = 0.0

    return result


def extract_hand_action_from_zarr(episode_dir: str) -> tuple[np.ndarray | None, str]:
    """Extract 48-D hand pose from one EgoVerse zarr episode.

    Returns:
        (N, 48) float32 array, or (None, reason_string).
    """
    import zarr

    try:
        group = zarr.open_group(episode_dir, mode="r")
    except Exception as e:
        return None, f"zarr open failed: {e}"

    # Read zarr.json for metadata
    zarr_json_path = Path(episode_dir) / "zarr.json"
    if zarr_json_path.exists():
        meta = json.loads(zarr_json_path.read_text())
        attrs = meta.get("attributes", {})
        embodiment = attrs.get("embodiment", "")
        num_frames = int(attrs.get("total_frames", -1))
    else:
        embodiment = ""
        num_frames = -1

    if embodiment in SKIP_EMBODIMENTS:
        return None, f"skipped embodiment: {embodiment}"

    fingertip_indices = (FINGERTIP_INDICES_ARIA if embodiment in ARIA_EMBODIMENTS
                         else FINGERTIP_INDICES_MEDIAPIPE)

    # Detect available arrays
    has_left_kp = "left.obs_keypoints" in group
    has_left_wrist = "left.obs_wrist_pose" in group
    has_right_kp = "right.obs_keypoints" in group
    has_right_wrist = "right.obs_wrist_pose" in group

    if not (has_left_kp or has_left_wrist or has_right_kp or has_right_wrist):
        return None, "no hand data arrays found"

    # obs_head_pose is required for world-to-head coordinate transformation
    if "obs_head_pose" not in group:
        return None, "no obs_head_pose for coordinate transformation"

    # Determine frame count from available arrays
    if num_frames <= 0:
        for key in ["left.obs_keypoints", "right.obs_keypoints",
                     "left.obs_wrist_pose", "right.obs_wrist_pose"]:
            if key in group:
                num_frames = group[key].shape[0]
                break
    if num_frames <= 0:
        return None, "cannot determine frame count"

    # Compute world-to-head transform from obs_head_pose.
    # obs_head_pose: (N, 7) = xyz + quat(wxyz), head/device pose in SLAM world frame.
    head_pose = np.array(group["obs_head_pose"][:num_frames], dtype=np.float64)
    R_h2w = quat_wxyz_to_rotmat(head_pose[:, 3:7])  # (N, 3, 3)
    R_w2h = np.transpose(R_h2w, (0, 2, 1))  # (N, 3, 3) inverse = transpose
    t_h2w = head_pose[:, :3]  # (N, 3)
    t_w2h = -np.einsum("nij,nj->ni", R_w2h, t_h2w)  # (N, 3)

    # Read arrays (bulk read for efficiency)
    left_kp = np.array(group["left.obs_keypoints"][:]) if has_left_kp else None
    left_wrist = np.array(group["left.obs_wrist_pose"][:]) if has_left_wrist else None
    right_kp = np.array(group["right.obs_keypoints"][:]) if has_right_kp else None
    right_wrist = np.array(group["right.obs_wrist_pose"][:]) if has_right_wrist else None

    left_action = _extract_one_hand(left_wrist, left_kp, num_frames, R_w2h, t_w2h,
                                    fingertip_indices)
    right_action = _extract_one_hand(right_wrist, right_kp, num_frames, R_w2h, t_w2h,
                                     fingertip_indices)

    action = np.concatenate([left_action, right_action], axis=-1)  # (N, 48)
    assert action.shape == (num_frames, HAND_ACTION_DIM), f"unexpected shape {action.shape}"
    return action, ""


def _stable_shard_id(uid: str, num_shards: int) -> int:
    h = hashlib.md5(uid.encode("utf-8")).hexdigest()
    return int(h, 16) % num_shards


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract 48-D hand actions from EgoVerse zarr episodes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--index_jsonl", required=True, help="EgoVerse index JSONL.")
    p.add_argument("--output_dir", default="data/egoverse/manifests/hand_action_shards",
                    help="Output directory for shard parquets.")
    p.add_argument("--min_frames", type=int, default=50, help="Skip episodes shorter than this.")
    p.add_argument("--shard_idx", type=int, default=0, help="This worker's shard index.")
    p.add_argument("--num_shards", type=int, default=1, help="Total number of shards.")
    p.add_argument("--resume", action="store_true", help="Skip episodes already in the shard parquet.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    index_path = Path(args.index_jsonl)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_file = out_dir / f"shard_{args.shard_idx:04d}.parquet"
    log_file = out_dir / f"shard_{args.shard_idx:04d}.log"

    # Load index
    records: list[dict[str, Any]] = []
    with index_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n < args.min_frames:
                continue
            if not rec.get("has_front_camera", False):
                continue
            emb = rec.get("embodiment", "")
            if emb in SKIP_EMBODIMENTS:
                continue
            records.append(rec)

    my_records = [r for r in records
                  if _stable_shard_id(r["episode_uid"], args.num_shards) == args.shard_idx]
    print(f"[shard {args.shard_idx}/{args.num_shards}] total={len(records)} mine={len(my_records)}")

    # Resume
    done_uids: set[str] = set()
    if args.resume and shard_file.exists():
        try:
            existing = pq.read_table(shard_file, columns=["episode_uid"])
            done_uids = set(existing.column("episode_uid").to_pylist())
            print(f"[resume] loaded {len(done_uids)} done episodes from {shard_file}")
        except Exception as e:
            print(f"[resume] failed to read existing shard: {e}")

    pq_schema = pa.schema([
        pa.field("episode_uid", pa.string()),
        pa.field("src_frame_idx", pa.int64()),
        pa.field("hand_action", pa.list_(pa.float32())),
    ])

    writer = pq.ParquetWriter(str(shard_file) + ".tmp", pq_schema)
    total_rows = 0
    processed = 0
    skipped_resume = 0
    skipped_reason = 0
    failed = 0
    t0 = time.time()

    for rec in tqdm(my_records, desc=f"shard-{args.shard_idx}"):
        ep_uid = rec["episode_uid"]
        if ep_uid in done_uids:
            skipped_resume += 1
            continue

        episode_dir = rec["episode_dir"]
        try:
            action, reason = extract_hand_action_from_zarr(episode_dir)
        except Exception as e:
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
    tmp_path = str(shard_file) + ".tmp"
    if os.path.exists(tmp_path):
        if args.resume and shard_file.exists():
            existing_table = pq.read_table(shard_file)
            new_table = pq.read_table(tmp_path)
            merged = pa.concat_tables([existing_table, new_table])
            pq.write_table(merged, shard_file)
            os.remove(tmp_path)
        else:
            os.replace(tmp_path, shard_file)

    elapsed = time.time() - t0
    print(f"[shard {args.shard_idx}] done: processed={processed} "
          f"skipped_resume={skipped_resume} skipped_reason={skipped_reason} "
          f"failed={failed} rows={total_rows} elapsed={elapsed:.0f}s")


if __name__ == "__main__":
    main()
