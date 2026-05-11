#!/usr/bin/env python3
"""Fix Aria and Scale wrist rot6d conventions to match EgoDex (post-processing step).

This script handles the **480p EgoVerse dataset** which contains mixed Aria
(bimanual, left_arm, right_arm) and Scale episodes.  Different R_FIX matrices
are applied based on the embodiment type of each episode.

Aria wrist convention (observed, all three sub-types identical):
  Right: col0=dorsum, col1=radial, col2=proximal
  Left:  col0=dorsum, col1=radial, col2=distal

Scale wrist convention (observed):
  Right: col0=ulnar, col1=palm, col2=distal
  Left:  col0=radial, col1=palm, col2=distal

EgoDex target convention:
  Right: col0=proximal, col1=dorsum, col2=radial
  Left:  col0=distal,   col1=palm,   col2=ulnar

Note: Scale's R_FIX happens to be identical to MECKA's R_FIX.

Usage:
    python scripts/data/fix_egoverse_480_rot6d_convention.py \\
        --data_root data/egoverse_hand_pretrain_lerobot_480 \\
        --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \\
        --manifest_dir data/egoverse/manifests/hand_action_shards \\
        --num_workers 16

    # Preview mode (no file modifications)
    python scripts/data/fix_egoverse_480_rot6d_convention.py \\
        --data_root data/egoverse_hand_pretrain_lerobot_480 \\
        --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \\
        --manifest_dir data/egoverse/manifests/hand_action_shards \\
        --num_workers 16 \\
        --dry_run

The script modifies files in-place (via atomic .tmp rename).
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

# ---------------------------------------------------------------------------
# R_FIX matrices — derived from visual inspection of wrist axis overlays
# All have det = +1 (proper rotations).
# ---------------------------------------------------------------------------

# Aria: [dorsum, radial, proximal] → [proximal, dorsum, radial]
R_FIX_RIGHT_ARIA = np.array([[0, 1, 0],
                               [0, 0, 1],
                               [1, 0, 0]], dtype=np.float64)

# Aria left: [dorsum, radial_L, distal] → [distal, palm, ulnar_L]
R_FIX_LEFT_ARIA = np.array([[ 0, -1,  0],
                              [ 0,  0, -1],
                              [ 1,  0,  0]], dtype=np.float64)

# Scale: [ulnar, palm, distal] → [proximal, dorsum, radial]  (same as MECKA)
R_FIX_RIGHT_SCALE = np.array([[ 0,  0, -1],
                                [ 0, -1,  0],
                                [-1,  0,  0]], dtype=np.float64)

# Scale left: [radial_L, palm, distal] → [distal, palm, ulnar_L]  (same as MECKA)
R_FIX_LEFT_SCALE = np.array([[ 0,  0, -1],
                               [ 0,  1,  0],
                               [ 1,  0,  0]], dtype=np.float64)

ARIA_EMBODIMENTS = {"aria_bimanual", "aria_left_arm", "aria_right_arm"}
SCALE_EMBODIMENTS = {"scale"}


# ---------------------------------------------------------------------------
# Rotation helpers (identical to fix_mecka_rot6d_convention.py)
# ---------------------------------------------------------------------------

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

    Rows where rot6d is all-zero (missing hand) are left untouched.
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


# ---------------------------------------------------------------------------
# Episode → embodiment mapping
# ---------------------------------------------------------------------------

def build_episode_embodiment_map(
    index_jsonl: str,
    manifest_dir: str,
) -> dict[int, str]:
    """Reconstruct the episode_idx → embodiment mapping.

    Reproduces the same filtering logic as convert_30hz_manifest_to_lerobot.py:
    iterate over index in order, inner-join on manifest UIDs, filter min_frames
    and has_front_camera.
    """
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

    mapping: dict[int, str] = {}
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
        mapping[episode_idx] = emb
        episode_idx += 1

    return mapping


# ---------------------------------------------------------------------------
# Per-file fix
# ---------------------------------------------------------------------------

def fix_parquet(
    parquet_path: Path,
    embodiment: str,
    dry_run: bool = False,
) -> int:
    """Fix one parquet file in-place. Returns number of rows processed."""
    if embodiment in ARIA_EMBODIMENTS:
        R_fix_left = R_FIX_LEFT_ARIA
        R_fix_right = R_FIX_RIGHT_ARIA
    elif embodiment in SCALE_EMBODIMENTS:
        R_fix_left = R_FIX_LEFT_SCALE
        R_fix_right = R_FIX_RIGHT_SCALE
    else:
        return 0

    table = pq.read_table(parquet_path)
    actions = np.array(table.column("action").to_pylist(), dtype=np.float32)
    N = len(actions)
    if N == 0:
        return 0

    left_rot6d = actions[:, 3:9].copy()
    right_rot6d = actions[:, 27:33].copy()

    actions[:, 3:9] = fix_rot6d(left_rot6d, R_fix_left)
    actions[:, 27:33] = fix_rot6d(right_rot6d, R_fix_right)

    if dry_run:
        left_diff = np.abs(actions[:, 3:9] - left_rot6d).max()
        right_diff = np.abs(actions[:, 27:33] - right_rot6d).max()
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


def _fix_parquet_wrapper(args):
    """Wrapper for multiprocessing (pickle-friendly)."""
    return fix_parquet(*args)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fix Aria/Scale wrist rot6d to match EgoDex (480p dataset).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_root", required=True,
                        help="LeRobot dataset root (480p).")
    parser.add_argument("--index_jsonl", required=True,
                        help="480p index JSONL (egoverse_index_480.jsonl).")
    parser.add_argument("--manifest_dir", required=True,
                        help="Hand action shard directory.")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Parallel workers.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Preview changes without modifying files.")
    args = parser.parse_args()

    data_dir = Path(args.data_root) / "data"
    if not data_dir.exists():
        print(f"ERROR: {data_dir} does not exist")
        return

    print("Building episode → embodiment mapping...")
    t0 = time.time()
    ep_emb = build_episode_embodiment_map(args.index_jsonl, args.manifest_dir)
    print(f"  Mapped {len(ep_emb)} episodes in {time.time() - t0:.1f}s")

    from collections import Counter
    emb_counts = Counter(ep_emb.values())
    for emb, cnt in sorted(emb_counts.items()):
        print(f"    {emb}: {cnt}")

    chunks_size = 1000
    info_path = Path(args.data_root) / "meta" / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        chunks_size = info.get("chunks_size", 1000)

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
            emb = ep_emb.get(ep_idx, "")
            if emb not in ARIA_EMBODIMENTS and emb not in SCALE_EMBODIMENTS:
                skipped += 1
                continue
            tasks.append((p, emb, args.dry_run))

        if not tasks:
            continue

        aria_n = sum(1 for _, e, _ in tasks if e in ARIA_EMBODIMENTS)
        scale_n = sum(1 for _, e, _ in tasks if e in SCALE_EMBODIMENTS)
        print(f"Processing {chunk_dir.name}: {len(tasks)} files "
              f"(aria={aria_n}, scale={scale_n})...")

        if args.num_workers > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
                futures = {
                    pool.submit(_fix_parquet_wrapper, t): t[0] for t in tasks
                }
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
                    rows = _fix_parquet_wrapper(t)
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
