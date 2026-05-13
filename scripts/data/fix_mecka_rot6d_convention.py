#!/usr/bin/env python3
"""Fix MECKA wrist rot6d convention to match EgoDex (post-processing step).

This script is **MECKA-embodiment only**. Other embodiments (Aria, Scale) have
different wrist local frame constructions and require their own correction
matrices — do NOT use this script for non-MECKA data.

The MECKA wrist local frame convention (from compute_hand_pose_xyzquat) is:
  X=ulnar, Y=dorsum-forward-mix, Z=distal
while EgoDex (ARKit) uses:
  X=proximal, Y=dorsum, Z=radial (right hand)

This script applies fixed rotation matrices (R_FIX_RIGHT, R_FIX_LEFT) to the
6D wrist rotation columns in each parquet file's 'action' column so that the
convention matches EgoDex.
Rows where rot6d is all-zero (missing hand; extract outputs 24D zeros for that
hand) are skipped — unchanged — avoiding NaNs from degenerate Gram-Schmidt.

Intended pipeline position: run BEFORE converting to GEAR format (Step 3.5),
so that GEAR stats (mean/std/min/max) are computed on the corrected data.

Usage:
    python scripts/data/fix_mecka_rot6d_convention.py \\
        --data_root /path/to/EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360 \\
        --num_workers 16

The script modifies files in-place (via atomic .tmp rename). Use --dry-run to preview.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

R_FIX_RIGHT = np.array([[0, 0, -1],
                         [0, -1, 0],
                         [-1, 0, 0]], dtype=np.float64)

R_FIX_LEFT = np.array([[0, 0, -1],
                        [0, 1, 0],
                        [1, 0, 0]], dtype=np.float64)


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    a1 = rot6d[..., :3].astype(np.float64)
    a2 = rot6d[..., 3:6].astype(np.float64)
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    dot = np.sum(b1 * a2, axis=-1, keepdims=True)
    b2 = a2 - dot * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[..., :3, 0], R[..., :3, 1]], axis=-1)


def fix_rot6d(rot6d: np.ndarray, R_fix: np.ndarray) -> np.ndarray:
    """Apply convention rotation to (N, 6) rot6d block.

    Rows where rot6d is all-zero (missing hand from extract) are left untouched.
    Without this guard, ``rot6d_to_matrix`` divides by zero and produces NaNs.
    Matches ``fix_egoverse_480_rot6d_convention.fix_rot6d`` behaviour.
    """
    norms = np.linalg.norm(rot6d, axis=-1)
    valid = norms > 1e-6
    if not np.any(valid):
        return rot6d.copy()
    result = rot6d.copy()
    R = rot6d_to_matrix(rot6d[valid])
    R_fixed = R @ R_fix
    result[valid] = rotmat_to_rot6d(R_fixed).astype(np.float32)
    return result


def fix_parquet(parquet_path: Path, dry_run: bool = False) -> int:
    """Fix one parquet file in-place. Returns number of rows processed."""
    table = pq.read_table(parquet_path)
    actions = np.array(table.column("action").to_pylist(), dtype=np.float32)
    N = len(actions)
    if N == 0:
        return 0

    # 48-D layout: left(24) + right(24)
    # Per hand: wrist_pos(3) + wrist_rot6d(6) + fingertips(15)
    # Left rot6d: indices 3:9
    # Right rot6d: indices 27:33
    left_rot6d = actions[:, 3:9].copy()
    right_rot6d = actions[:, 27:33].copy()

    actions[:, 3:9] = fix_rot6d(left_rot6d, R_FIX_LEFT)
    actions[:, 27:33] = fix_rot6d(right_rot6d, R_FIX_RIGHT)

    if dry_run:
        left_diff = np.abs(actions[:, 3:9] - left_rot6d).max()
        right_diff = np.abs(actions[:, 27:33] - right_rot6d).max()
        print(f"  [dry-run] {parquet_path.name}: {N} rows, max_diff left={left_diff:.6f} right={right_diff:.6f}")
        return N

    col_idx = table.schema.get_field_index("action")
    original_type = table.schema.field(col_idx).type
    new_action_col = pa.array([row.tolist() for row in actions], type=original_type)
    new_table = table.set_column(col_idx, table.schema.field(col_idx), new_action_col)

    tmp_path = str(parquet_path) + ".tmp"
    pq.write_table(new_table, tmp_path)
    os.replace(tmp_path, parquet_path)
    return N


def main():
    parser = argparse.ArgumentParser(
        description="Fix MECKA wrist rot6d convention to match EgoDex (MECKA only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_root", required=True, help="LeRobot dataset root directory.")
    parser.add_argument("--num_workers", type=int, default=1, help="Parallel workers (per chunk).")
    parser.add_argument("--dry_run", action="store_true", help="Preview changes without modifying files.")
    args = parser.parse_args()

    data_dir = Path(args.data_root) / "data"
    if not data_dir.exists():
        print(f"ERROR: {data_dir} does not exist")
        return

    chunks = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    print(f"Found {len(chunks)} chunks in {data_dir}")

    total_files = 0
    total_rows = 0
    t0 = time.time()

    for chunk_dir in chunks:
        parquets = sorted(chunk_dir.glob("*.parquet"))
        print(f"Processing {chunk_dir.name}: {len(parquets)} files...")

        if args.num_workers > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
                futures = {
                    pool.submit(fix_parquet, p, args.dry_run): p for p in parquets
                }
                for fut in as_completed(futures):
                    try:
                        rows = fut.result()
                        total_rows += rows
                        total_files += 1
                    except Exception as e:
                        print(f"  ERROR {futures[fut]}: {e}")
        else:
            for p in parquets:
                try:
                    rows = fix_parquet(p, args.dry_run)
                    total_rows += rows
                    total_files += 1
                except Exception as e:
                    print(f"  ERROR {p}: {e}")

    elapsed = time.time() - t0
    action = "previewed" if args.dry_run else "fixed"
    print(f"\nDone: {action} {total_files} files, {total_rows} total rows in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
