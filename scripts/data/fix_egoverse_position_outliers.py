#!/usr/bin/env python3
"""Zero out anomalous hand-action frames with physically impossible positions.

This is a post-processing script for already-extracted LeRobot parquet data.
It is functionally equivalent to the outlier-threshold logic added to
``_extract_one_hand`` in ``extract_egoverse_hand_actions.py``.

For each frame, if a hand's non-rot6d position dimensions have absolute value
exceeding the threshold, that hand's entire 24-D action is set to zero.

Action layout (48-D):
  Left:  [0:3]=wrist_pos  [3:9]=rot6d  [9:24]=fingertips(5×3D)
  Right: [24:27]=wrist_pos [27:33]=rot6d [33:48]=fingertips(5×3D)

Position dims checked per hand:
  Left:  [0:3] + [9:24]   (wrist_pos + fingertips = 18D)
  Right: [24:27] + [33:48] (wrist_pos + fingertips = 18D)

A hand is marked anomalous when:
  1. Its position dims are NOT all-zero (not a missing frame), AND
  2. max(abs(position_dims)) > threshold.

Anomalous hands have all 24D set to zero.  The two hands in each frame are
treated independently.

**Equivalence with extract script**: The outlier detection logic here is
identical to the threshold check in ``_extract_one_hand``.  The extract
script checks per-hand position dims (``[0:3]+[9:24]``) after world→head
transform and zeros the 24D result; this script checks the same dims in
the final parquet and zeros the same 24D half.  ``fix_rot6d`` only touches
dims ``[3:9]`` and ``[27:33]``; ``fix_aria_fingertip`` only re-extracts
``[9:24]`` and ``[33:48]`` from valid zarr data (reasonable values).
Neither affects position-based outlier detection.  Therefore:
  old_extract + this_fix_script ≡ new_extract (with threshold)

Pipeline position: can run BEFORE or AFTER rot6d fix and fingertip fix.

Usage:
    python scripts/data/fix_egoverse_position_outliers.py \
        --data_root data/egoverse_hand_pretrain_lerobot_480 \
        --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
        --manifest_dir data/egoverse/manifests/hand_action_shards \
        --threshold 2.0 \
        --num_workers 16

    # Preview mode (no file modifications)
    python scripts/data/fix_egoverse_position_outliers.py \
        --data_root data/egoverse_hand_pretrain_lerobot_480 \
        --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
        --manifest_dir data/egoverse/manifests/hand_action_shards \
        --threshold 2.0 \
        --dry_run

The script modifies files in-place (via atomic .tmp rename).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ARIA_EMBODIMENTS = {"aria_bimanual", "aria_left_arm", "aria_right_arm"}
SCALE_EMBODIMENTS = {"scale"}

LEFT_POS_DIMS = list(range(0, 3)) + list(range(9, 24))
RIGHT_POS_DIMS = list(range(24, 27)) + list(range(33, 48))


# ---------------------------------------------------------------------------
# Episode → embodiment mapping (same logic as fix_egoverse_480_rot6d_convention)
# ---------------------------------------------------------------------------

def build_episode_embodiment_map(
    index_jsonl: str,
    manifest_dir: str,
) -> dict[int, str]:
    """Reconstruct episode_idx → embodiment mapping."""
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
    for fp in sorted(manifest_path.glob("shard_*.parquet")):
        if fp.stat().st_size == 0:
            continue
        t = pq.read_table(fp, columns=["episode_uid"])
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
        mapping[episode_idx] = rec.get("embodiment", "")
        episode_idx += 1
    return mapping


# ---------------------------------------------------------------------------
# Per-file fix
# ---------------------------------------------------------------------------

def fix_parquet(
    parquet_path: Path,
    threshold: float,
    dry_run: bool = False,
) -> tuple[int, int, int]:
    """Fix one parquet file. Returns (total_rows, left_outliers, right_outliers)."""
    table = pq.read_table(parquet_path)
    actions = np.array(table.column("action").to_pylist(), dtype=np.float32)
    N = len(actions)
    if N == 0:
        return 0, 0, 0

    left_pos = actions[:, LEFT_POS_DIMS]
    right_pos = actions[:, RIGHT_POS_DIMS]

    left_nonzero = np.any(left_pos != 0, axis=1)
    right_nonzero = np.any(right_pos != 0, axis=1)

    left_max_abs = np.max(np.abs(left_pos), axis=1)
    right_max_abs = np.max(np.abs(right_pos), axis=1)

    left_outlier = left_nonzero & (left_max_abs > threshold)
    right_outlier = right_nonzero & (right_max_abs > threshold)

    n_left = int(np.sum(left_outlier))
    n_right = int(np.sum(right_outlier))

    if n_left == 0 and n_right == 0:
        return N, 0, 0

    if dry_run:
        max_l = float(left_max_abs[left_outlier].max()) if n_left > 0 else 0.0
        max_r = float(right_max_abs[right_outlier].max()) if n_right > 0 else 0.0
        print(f"  [dry-run] {parquet_path.name}: "
              f"{N} rows, outliers L={n_left} (max={max_l:.1f}) "
              f"R={n_right} (max={max_r:.1f})", flush=True)
        return N, n_left, n_right

    if n_left > 0:
        actions[left_outlier, :24] = 0.0
    if n_right > 0:
        actions[right_outlier, 24:] = 0.0

    col_idx = table.schema.get_field_index("action")
    original_type = table.schema.field(col_idx).type
    new_action_col = pa.array([row.tolist() for row in actions], type=original_type)
    new_table = table.set_column(col_idx, table.schema.field(col_idx), new_action_col)

    tmp_path = str(parquet_path) + ".tmp"
    pq.write_table(new_table, tmp_path)
    os.replace(tmp_path, parquet_path)
    return N, n_left, n_right


def _fix_wrapper(args):
    return fix_parquet(*args)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Zero out position-outlier hand-action frames (with per-embodiment stats).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_root", required=True,
                        help="LeRobot dataset root.")
    parser.add_argument("--index_jsonl", required=True,
                        help="480p index JSONL for embodiment mapping.")
    parser.add_argument("--manifest_dir", required=True,
                        help="Hand action shard directory.")
    parser.add_argument("--threshold", type=float, default=2.0,
                        help="Absolute position threshold in metres.")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Parallel workers.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Preview changes without modifying files.")
    args = parser.parse_args()

    data_dir = Path(args.data_root) / "data"
    if not data_dir.exists():
        print(f"ERROR: {data_dir} does not exist")
        return

    threshold = args.threshold

    print("Building episode → embodiment mapping ...", flush=True)
    t0 = time.time()
    ep_emb = build_episode_embodiment_map(args.index_jsonl, args.manifest_dir)
    print(f"  Mapped {len(ep_emb)} episodes in {time.time() - t0:.1f}s", flush=True)

    from collections import Counter
    emb_counts = Counter(ep_emb.values())
    for emb, cnt in sorted(emb_counts.items()):
        print(f"    {emb}: {cnt}", flush=True)

    chunks = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    print(f"\nProcessing {len(chunks)} chunks, threshold={threshold}m, "
          f"dry_run={args.dry_run}\n", flush=True)

    # Per-embodiment-group stats
    group_stats: dict[str, dict[str, int]] = defaultdict(lambda: {
        "episodes": 0, "frames": 0,
        "outlier_episodes": 0, "outlier_frames_left": 0, "outlier_frames_right": 0,
    })

    total_files = 0
    skipped = 0
    t0 = time.time()

    for chunk_dir in chunks:
        parquets = sorted(chunk_dir.glob("*.parquet"))
        chunk_aria_out = 0
        chunk_scale_out = 0

        for p in parquets:
            ep_idx = int(p.stem.split("_")[1])
            emb = ep_emb.get(ep_idx, "")

            if emb in ARIA_EMBODIMENTS:
                grp = "aria"
            elif emb in SCALE_EMBODIMENTS:
                grp = "scale"
            else:
                skipped += 1
                continue

            rows, nl, nr = fix_parquet(p, threshold, args.dry_run)
            s = group_stats[grp]
            s["episodes"] += 1
            s["frames"] += rows
            if nl > 0 or nr > 0:
                s["outlier_episodes"] += 1
                s["outlier_frames_left"] += nl
                s["outlier_frames_right"] += nr
                if grp == "aria":
                    chunk_aria_out += nl + nr
                else:
                    chunk_scale_out += nl + nr

            total_files += 1

        elapsed = time.time() - t0
        aria_s = group_stats["aria"]
        scale_s = group_stats["scale"]
        print(f"  {chunk_dir.name}: files={total_files} ({elapsed:.0f}s) | "
              f"chunk_outliers: aria={chunk_aria_out} scale={chunk_scale_out} | "
              f"cumul: aria_ep={aria_s['outlier_episodes']}({aria_s['outlier_frames_left']}L+{aria_s['outlier_frames_right']}R) "
              f"scale_ep={scale_s['outlier_episodes']}({scale_s['outlier_frames_left']}L+{scale_s['outlier_frames_right']}R)",
              flush=True)

    elapsed = time.time() - t0
    action_word = "previewed" if args.dry_run else "fixed"
    print(f"\n{'='*70}", flush=True)
    print(f"DONE: {action_word} {total_files} files ({skipped} skipped) in {elapsed:.1f}s",
          flush=True)
    print(f"Threshold: {threshold}m", flush=True)
    print(f"{'='*70}", flush=True)

    for grp in ["aria", "scale"]:
        s = group_stats[grp]
        print(f"\n--- {grp.upper()} ---", flush=True)
        print(f"  Total episodes:        {s['episodes']}", flush=True)
        print(f"  Total frames:          {s['frames']}", flush=True)
        print(f"  Outlier episodes:      {s['outlier_episodes']}", flush=True)
        print(f"  Outlier frames (left): {s['outlier_frames_left']}", flush=True)
        print(f"  Outlier frames (right):{s['outlier_frames_right']}", flush=True)

    print(flush=True)


if __name__ == "__main__":
    main()
