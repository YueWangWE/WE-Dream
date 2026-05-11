#!/usr/bin/env python3
"""Fix Aria fingertip positions in the 480p LeRobot dataset.

Project Aria's hand tracking uses a DIFFERENT 21-keypoint ordering from the
MediaPipe convention used by MECKA and Scale:

  Aria:     [0]=thumb_tip, [1]=index_tip, [2]=middle_tip, [3]=ring_tip,
            [4]=pinky_tip, [5]=wrist, ..., [20]=palm_center
  MediaPipe:[0]=wrist, ..., [4]=thumb_tip, [8]=index_tip, [12]=middle_tip,
            [16]=ring_tip, [20]=pinky_tip

Our extraction script originally used MediaPipe indices [4,8,12,16,20] for
ALL embodiments.  For Aria episodes, the correct indices are [0,1,2,3,4].

This script re-extracts the 5 fingertip 3D positions (15D per hand) from
the original zarr obs_keypoints for each Aria episode, transforms them to
head/device frame, and patches the parquet action columns in-place.

Action layout (48-D):
  Left hand  [0:3]=wrist_pos, [3:9]=wrist_rot6d, [9:24]=5 fingertips × 3D
  Right hand [24:27]=wrist_pos, [27:33]=wrist_rot6d, [33:48]=5 fingertips × 3D

This script ONLY modifies columns [9:24] and [33:48] for Aria episodes.
Wrist pose (position + rotation) is left untouched.

Intended pipeline position: BEFORE rot6d convention fix and BEFORE GEAR
conversion.  However, since fingertip columns and rot6d columns are
independent, the order relative to rot6d fix doesn't matter.

Usage:
    python scripts/data/fix_aria_fingertip_indices.py \\
        --data_root data/egoverse_hand_pretrain_lerobot_480 \\
        --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \\
        --manifest_dir data/egoverse/manifests/hand_action_shards \\
        --num_workers 16

    # Preview mode
    python scripts/data/fix_aria_fingertip_indices.py \\
        --data_root data/egoverse_hand_pretrain_lerobot_480 \\
        --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \\
        --manifest_dir data/egoverse/manifests/hand_action_shards \\
        --dry_run
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ARIA_EMBODIMENTS = {"aria_bimanual", "aria_left_arm", "aria_right_arm"}

FINGERTIP_INDICES_ARIA = [0, 1, 2, 3, 4]


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], axis=-1),
        np.stack([2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], axis=-1),
        np.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], axis=-1),
    ], axis=-2)


def extract_fingertips_head_frame(
    keypoints: np.ndarray,
    R_w2h: np.ndarray,
    t_w2h: np.ndarray,
    fingertip_indices: list[int],
) -> np.ndarray:
    """Extract 15-D fingertip positions in head frame from world-frame keypoints.

    Args:
        keypoints: (N, 63) world-frame 21×3 keypoints.
        R_w2h: (N, 3, 3) world-to-head rotation.
        t_w2h: (N, 3) world-to-head translation.
        fingertip_indices: 5 indices for [thumb, index, middle, ring, pinky] tips.

    Returns:
        (N, 15) fingertip positions in head frame.
    """
    N = keypoints.shape[0]
    kp_3d = keypoints.reshape(N, 21, 3)
    parts = []
    for idx in fingertip_indices:
        fp_world = kp_3d[:, idx, :]
        fp_head = np.einsum("nij,nj->ni", R_w2h, fp_world) + t_w2h
        parts.append(fp_head.astype(np.float32))
    return np.concatenate(parts, axis=-1)


# ---------------------------------------------------------------------------
# Episode → embodiment + zarr path mapping
# ---------------------------------------------------------------------------

def build_episode_map(
    index_jsonl: str,
    manifest_dir: str,
) -> dict[int, dict[str, str]]:
    """Build episode_idx → {embodiment, episode_dir} mapping for Aria episodes."""
    records: list[dict[str, Any]] = []
    with open(index_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            records.append(rec)

    manifest_uids: set[str] = set()
    manifest_path = Path(manifest_dir)
    for f in sorted(manifest_path.glob("shard_*.parquet")):
        if f.stat().st_size == 0:
            continue
        t = pq.read_table(f, columns=["episode_uid"])
        manifest_uids.update(set(t.column("episode_uid").to_pylist()))

    mapping: dict[int, dict[str, str]] = {}
    episode_idx = 0
    for rec in records:
        uid = rec["episode_uid"]
        if rec.get("num_frames", 0) < 50:
            continue
        if not rec.get("has_front_camera", False):
            continue
        if uid not in manifest_uids:
            continue
        emb = rec.get("embodiment", "")
        if emb in ARIA_EMBODIMENTS:
            mapping[episode_idx] = {
                "embodiment": emb,
                "episode_dir": rec["episode_dir"],
            }
        episode_idx += 1

    return mapping


# ---------------------------------------------------------------------------
# Per-file fix
# ---------------------------------------------------------------------------

def fix_parquet(
    parquet_path: Path,
    episode_dir: str,
    embodiment: str,
    dry_run: bool = False,
) -> int:
    """Fix fingertip columns for one Aria parquet. Returns rows processed."""
    import zarr

    table = pq.read_table(parquet_path)
    actions = np.array(table.column("action").to_pylist(), dtype=np.float32)
    N = len(actions)
    if N == 0:
        return 0

    try:
        group = zarr.open_group(episode_dir, mode="r")
    except Exception as e:
        print(f"  WARNING: cannot open zarr {episode_dir}: {e}")
        return 0

    if "obs_head_pose" not in group:
        print(f"  WARNING: no obs_head_pose in {episode_dir}")
        return 0

    zarr_json_path = Path(episode_dir) / "zarr.json"
    if zarr_json_path.exists():
        meta = json.loads(zarr_json_path.read_text())
        num_frames = int(meta.get("attributes", {}).get("total_frames", N))
    else:
        num_frames = N

    head_pose = np.array(group["obs_head_pose"][:num_frames], dtype=np.float64)
    R_h2w = quat_wxyz_to_rotmat(head_pose[:, 3:7])
    R_w2h = np.transpose(R_h2w, (0, 2, 1))
    t_h2w = head_pose[:, :3]
    t_w2h = -np.einsum("nij,nj->ni", R_w2h, t_h2w)

    has_left = embodiment in {"aria_bimanual", "aria_left_arm"}
    has_right = embodiment in {"aria_bimanual", "aria_right_arm"}

    old_left_ft = actions[:, 9:24].copy()
    old_right_ft = actions[:, 33:48].copy()

    if has_left and "left.obs_keypoints" in group:
        left_kp = np.array(group["left.obs_keypoints"][:num_frames], dtype=np.float64)
        new_left = extract_fingertips_head_frame(
            left_kp, R_w2h, t_w2h, FINGERTIP_INDICES_ARIA)
        actions[:N, 9:24] = new_left[:N]

    if has_right and "right.obs_keypoints" in group:
        right_kp = np.array(group["right.obs_keypoints"][:num_frames], dtype=np.float64)
        new_right = extract_fingertips_head_frame(
            right_kp, R_w2h, t_w2h, FINGERTIP_INDICES_ARIA)
        actions[:N, 33:48] = new_right[:N]

    if dry_run:
        left_diff = np.abs(actions[:, 9:24] - old_left_ft).max()
        right_diff = np.abs(actions[:, 33:48] - old_right_ft).max()
        print(f"  [dry-run] {parquet_path.name} ({embodiment}): "
              f"{N} rows, max_diff L={left_diff:.6f} R={right_diff:.6f}")
        return N

    col_idx = table.schema.get_field_index("action")
    original_type = table.schema.field(col_idx).type
    new_action_col = pa.array([row.tolist() for row in actions], type=original_type)
    new_table = table.set_column(col_idx, table.schema.field(col_idx), new_action_col)

    tmp_path = str(parquet_path) + ".tmp"
    pq.write_table(new_table, tmp_path)
    os.replace(tmp_path, parquet_path)
    return N


def _fix_wrapper(args):
    return fix_parquet(*args)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fix Aria fingertip indices in 480p LeRobot dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_root", required=True,
                        help="LeRobot dataset root (480p).")
    parser.add_argument("--index_jsonl", required=True,
                        help="480p index JSONL.")
    parser.add_argument("--manifest_dir", required=True,
                        help="Hand action shard directory.")
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_root) / "data"
    if not data_dir.exists():
        print(f"ERROR: {data_dir} does not exist")
        return

    print("Building episode → embodiment/zarr mapping for Aria episodes...")
    t0 = time.time()
    ep_map = build_episode_map(args.index_jsonl, args.manifest_dir)
    print(f"  Found {len(ep_map)} Aria episodes in {time.time() - t0:.1f}s")

    from collections import Counter
    emb_counts = Counter(v["embodiment"] for v in ep_map.values())
    for emb, cnt in sorted(emb_counts.items()):
        print(f"    {emb}: {cnt}")

    chunks = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    print(f"\nFound {len(chunks)} chunks in {data_dir}")

    total_files = 0
    total_rows = 0
    skipped = 0
    t0 = time.time()

    for chunk_dir in chunks:
        parquets = sorted(chunk_dir.glob("*.parquet"))
        tasks = []
        for p in parquets:
            ep_idx = int(p.stem.split("_")[1])
            info = ep_map.get(ep_idx)
            if info is None:
                skipped += 1
                continue
            tasks.append((p, info["episode_dir"], info["embodiment"], args.dry_run))

        if not tasks:
            continue

        print(f"Processing {chunk_dir.name}: {len(tasks)} Aria files...")

        if args.num_workers > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
                futures = {pool.submit(_fix_wrapper, t): t[0] for t in tasks}
                for fut in as_completed(futures):
                    try:
                        rows = fut.result()
                        total_rows += rows
                        total_files += 1
                    except Exception as e:
                        print(f"  ERROR {futures[fut]}: {e}")
        else:
            for t in tasks:
                try:
                    rows = _fix_wrapper(t)
                    total_rows += rows
                    total_files += 1
                except Exception as e:
                    print(f"  ERROR {t[0]}: {e}")

    elapsed = time.time() - t0
    action = "previewed" if args.dry_run else "fixed"
    print(f"\nDone: {action} {total_files} files ({skipped} skipped), "
          f"{total_rows} total rows in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
