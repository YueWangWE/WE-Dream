#!/usr/bin/env python3
"""Extract 48-D hand pose actions from EgoDex HDF5 files.

For each frame, extracts a 48-D vector in the **camera frame**:
  Per hand (24D): wrist_pos(3) + wrist_rot6d(6) + thumb_tip(3) + index_tip(3)
                  + middle_tip(3) + ring_tip(3) + pinky_tip(3)
  Total: left(24) + right(24) = 48D

Output schema matches the LAM extractor: (episode_uid, src_frame_idx, hand_action).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

HAND_ACTION_DIM = 48

LEFT_FINGERTIP_KEYS = [
    "leftThumbTip",
    "leftIndexFingerTip",
    "leftMiddleFingerTip",
    "leftRingFingerTip",
    "leftLittleFingerTip",
]
RIGHT_FINGERTIP_KEYS = [
    "rightThumbTip",
    "rightIndexFingerTip",
    "rightMiddleFingerTip",
    "rightRingFingerTip",
    "rightLittleFingerTip",
]
LEFT_WRIST_KEY = "leftHand"
RIGHT_WRIST_KEY = "rightHand"
CAMERA_KEY = "camera"


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrices to 6-D continuous representation.

    Takes the first two columns of the rotation matrix (Zhou et al., CVPR 2019).

    Args:
        R: (..., 3, 3) rotation matrices.
    Returns:
        (..., 6) 6-D rotation vectors.
    """
    return np.concatenate([R[..., :3, 0], R[..., :3, 1]], axis=-1)


def extract_hand_action_from_hdf5(h5_path: str, min_confidence: float = 0.0) -> np.ndarray | None:
    """Extract 48-D hand pose per frame from a single EgoDex HDF5.

    All positions/rotations are transformed to the **camera frame**.

    Returns:
        (N, 48) float32 array, or None if the file is missing required keys.
    """
    with h5py.File(h5_path, "r") as f:
        tf = f["transforms"]
        if CAMERA_KEY not in tf or LEFT_WRIST_KEY not in tf or RIGHT_WRIST_KEY not in tf:
            return None

        T_cam = np.array(tf[CAMERA_KEY], dtype=np.float64)  # (N, 4, 4)
        N = T_cam.shape[0]

        # Camera transform in EgoDex (ARKit) is camera-to-world.
        # Invert to get world-to-camera for transforming points/rotations.
        T_w2c = np.linalg.inv(T_cam)  # (N, 4, 4)
        R_w2c = T_w2c[:, :3, :3]  # (N, 3, 3)
        t_w2c = T_w2c[:, :3, 3]   # (N, 3)

        def _pos_in_cam(key: str) -> np.ndarray:
            """Get joint position in camera frame. Returns (N, 3)."""
            T_joint = np.array(tf[key], dtype=np.float64)[:N]  # (N, 4, 4)
            p_world = T_joint[:, :3, 3]  # (N, 3)
            # p_cam = R_w2c @ p_world + t_w2c
            p_cam = np.einsum("nij,nj->ni", R_w2c, p_world) + t_w2c
            return p_cam.astype(np.float32)

        def _rot6d_in_cam(key: str) -> np.ndarray:
            """Get joint 6-D rotation in camera frame. Returns (N, 6)."""
            T_joint = np.array(tf[key], dtype=np.float64)[:N]
            R_world = T_joint[:, :3, :3]  # (N, 3, 3)
            R_cam = np.einsum("nij,njk->nik", R_w2c, R_world)  # (N, 3, 3)
            return rotmat_to_rot6d(R_cam).astype(np.float32)

        parts: list[np.ndarray] = []

        # Left hand: wrist_pos(3) + wrist_rot6d(6) + 5 fingertips(15) = 24D
        if LEFT_WRIST_KEY in tf:
            parts.append(_pos_in_cam(LEFT_WRIST_KEY))
            parts.append(_rot6d_in_cam(LEFT_WRIST_KEY))
            for fk in LEFT_FINGERTIP_KEYS:
                if fk in tf:
                    parts.append(_pos_in_cam(fk))
                else:
                    parts.append(np.zeros((N, 3), dtype=np.float32))
        else:
            parts.append(np.zeros((N, 24), dtype=np.float32))

        # Right hand: same layout
        if RIGHT_WRIST_KEY in tf:
            parts.append(_pos_in_cam(RIGHT_WRIST_KEY))
            parts.append(_rot6d_in_cam(RIGHT_WRIST_KEY))
            for fk in RIGHT_FINGERTIP_KEYS:
                if fk in tf:
                    parts.append(_pos_in_cam(fk))
                else:
                    parts.append(np.zeros((N, 3), dtype=np.float32))
        else:
            parts.append(np.zeros((N, 24), dtype=np.float32))

        action = np.concatenate(parts, axis=-1)  # (N, 48)
        assert action.shape == (N, HAND_ACTION_DIM), f"unexpected shape {action.shape}"
        return action


def _stable_shard_id(uid: str, num_shards: int) -> int:
    h = hashlib.md5(uid.encode("utf-8")).hexdigest()
    return int(h, 16) % num_shards


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract 48-D hand actions from EgoDex HDF5 files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--index_jsonl", required=True, help="EgoDex index JSONL from index_egodex_dataset.py.")
    p.add_argument("--output_dir", default="data/egodex/manifests/hand_action_shards",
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
            if not rec.get("mp4_exists", False):
                continue
            records.append(rec)

    # Filter to this shard
    my_records = [r for r in records
                  if _stable_shard_id(r["episode_uid"], args.num_shards) == args.shard_idx]
    print(f"[shard {args.shard_idx}/{args.num_shards}] total={len(records)} mine={len(my_records)}")

    # Resume: load existing shard and skip done episodes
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
    skipped = 0
    failed = 0
    t0 = time.time()

    for rec in tqdm(my_records, desc=f"shard-{args.shard_idx}"):
        ep_uid = rec["episode_uid"]
        if ep_uid in done_uids:
            skipped += 1
            continue

        h5_path = rec["hdf5_path"]
        try:
            action = extract_hand_action_from_hdf5(h5_path)
        except Exception as e:
            failed += 1
            with log_file.open("a") as lf:
                lf.write(f"FAIL {ep_uid}: {e}\n")
            continue

        if action is None:
            failed += 1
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
    # Atomic rename
    tmp_path = str(shard_file) + ".tmp"
    if os.path.exists(tmp_path):
        if args.resume and shard_file.exists():
            # Append mode: merge existing + new
            existing_table = pq.read_table(shard_file)
            new_table = pq.read_table(tmp_path)
            merged = pa.concat_tables([existing_table, new_table])
            pq.write_table(merged, shard_file)
            os.remove(tmp_path)
        else:
            os.replace(tmp_path, shard_file)

    elapsed = time.time() - t0
    print(f"[shard {args.shard_idx}] done: processed={processed} skipped={skipped} "
          f"failed={failed} rows={total_rows} elapsed={elapsed:.0f}s")


if __name__ == "__main__":
    main()
