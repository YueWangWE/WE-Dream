#!/usr/bin/env python3
"""Full scan of 480p LeRobot parquets to detect position outliers per embodiment.

Builds the same episode_idx → embodiment reverse index as fix_egoverse_480_rot6d_convention.py,
then reads every parquet row and checks all position/fingertip dimensions for abs > threshold.

Action layout (48-D):
  Left:  [0:3]=wrist_pos  [3:9]=rot6d  [9:24]=fingertips(5×3D)
  Right: [24:27]=wrist_pos [27:33]=rot6d [33:48]=fingertips(5×3D)

Position dims (checked): [0:3], [9:24], [24:27], [33:48]  → 36D total
Rot6d dims (not checked): [3:9], [27:33]                   → 12D total

Usage:
    python scripts/data/scan_position_outliers.py \
        --data_root /path/to/EgoVerse_hand_pretrain_lerobot_aria_scale_480 \
        --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
        --manifest_dir data/egoverse/manifests/hand_action_shards \
        --threshold 2.0
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ARIA_EMBODIMENTS = {"aria_bimanual", "aria_left_arm", "aria_right_arm"}
SCALE_EMBODIMENTS = {"scale"}

LEFT_POS_DIMS = list(range(0, 3)) + list(range(9, 24))
RIGHT_POS_DIMS = list(range(24, 27)) + list(range(33, 48))
ALL_POS_DIMS = LEFT_POS_DIMS + RIGHT_POS_DIMS


def build_episode_embodiment_map(index_jsonl: str, manifest_dir: str) -> dict[int, str]:
    records = []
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--index_jsonl", required=True)
    parser.add_argument("--manifest_dir", required=True)
    parser.add_argument("--threshold", type=float, default=2.0,
                        help="Absolute position threshold (meters).")
    args = parser.parse_args()

    threshold = args.threshold
    data_dir = Path(args.data_root) / "data"

    print("Building episode → embodiment mapping...")
    t0 = time.time()
    ep_emb = build_episode_embodiment_map(args.index_jsonl, args.manifest_dir)
    print(f"  Mapped {len(ep_emb)} episodes in {time.time() - t0:.1f}s")

    from collections import Counter
    emb_counts = Counter(ep_emb.values())
    for emb, cnt in sorted(emb_counts.items()):
        print(f"    {emb}: {cnt}")

    chunks = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    print(f"\nScanning {len(chunks)} chunks, threshold={threshold}m ...")

    stats_by_emb: dict[str, dict] = defaultdict(lambda: {
        "total_episodes": 0,
        "total_frames": 0,
        "outlier_episodes": 0,
        "outlier_frames_left": 0,
        "outlier_frames_right": 0,
        "max_abs_left_pos": 0.0,
        "max_abs_right_pos": 0.0,
        "outlier_ep_list": [],
    })

    total_files = 0
    skipped = 0
    t0 = time.time()

    for chunk_dir in chunks:
        parquets = sorted(chunk_dir.glob("*.parquet"))
        for p in parquets:
            ep_idx = int(p.stem.split("_")[1])
            emb = ep_emb.get(ep_idx, "")
            if emb not in ARIA_EMBODIMENTS and emb not in SCALE_EMBODIMENTS:
                skipped += 1
                continue

            emb_group = "aria" if emb in ARIA_EMBODIMENTS else "scale"
            s = stats_by_emb[emb_group]

            table = pq.read_table(p, columns=["action"])
            actions = np.array(table.column("action").to_pylist(), dtype=np.float32)
            N = len(actions)
            if N == 0:
                continue

            s["total_episodes"] += 1
            s["total_frames"] += N

            left_pos = actions[:, LEFT_POS_DIMS]
            right_pos = actions[:, RIGHT_POS_DIMS]

            is_left_nonzero = np.any(left_pos != 0, axis=1)
            is_right_nonzero = np.any(right_pos != 0, axis=1)

            left_abs_max_per_frame = np.max(np.abs(left_pos), axis=1)
            right_abs_max_per_frame = np.max(np.abs(right_pos), axis=1)

            left_outlier = is_left_nonzero & (left_abs_max_per_frame > threshold)
            right_outlier = is_right_nonzero & (right_abs_max_per_frame > threshold)

            n_left = int(np.sum(left_outlier))
            n_right = int(np.sum(right_outlier))

            if n_left > 0 or n_right > 0:
                s["outlier_episodes"] += 1
                s["outlier_frames_left"] += n_left
                s["outlier_frames_right"] += n_right

                ep_max_l = float(left_abs_max_per_frame[left_outlier].max()) if n_left > 0 else 0.0
                ep_max_r = float(right_abs_max_per_frame[right_outlier].max()) if n_right > 0 else 0.0

                s["outlier_ep_list"].append({
                    "ep_idx": ep_idx,
                    "emb": emb,
                    "file": str(p),
                    "total_frames": N,
                    "left_outlier_frames": n_left,
                    "right_outlier_frames": n_right,
                    "max_abs_left": ep_max_l,
                    "max_abs_right": ep_max_r,
                })

            cur_max_l = float(left_abs_max_per_frame.max()) if N > 0 else 0.0
            cur_max_r = float(right_abs_max_per_frame.max()) if N > 0 else 0.0
            s["max_abs_left_pos"] = max(s["max_abs_left_pos"], cur_max_l)
            s["max_abs_right_pos"] = max(s["max_abs_right_pos"], cur_max_r)

            total_files += 1

        elapsed = time.time() - t0
        print(f"  {chunk_dir.name} done ({total_files} files, {elapsed:.0f}s)", flush=True)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"SCAN COMPLETE: {total_files} files scanned, {skipped} skipped, {elapsed:.1f}s")
    print(f"Threshold: {threshold}m")
    print(f"{'='*60}\n")

    report = {}
    for emb_group in ["aria", "scale"]:
        s = stats_by_emb[emb_group]
        report[emb_group] = {
            "total_episodes": s["total_episodes"],
            "total_frames": s["total_frames"],
            "max_abs_left_pos": s["max_abs_left_pos"],
            "max_abs_right_pos": s["max_abs_right_pos"],
            "outlier_episodes": s["outlier_episodes"],
            "outlier_frames_left": s["outlier_frames_left"],
            "outlier_frames_right": s["outlier_frames_right"],
            "outlier_ep_details": s["outlier_ep_list"],
        }
        print(f"--- {emb_group.upper()} ---")
        print(f"  Total episodes: {s['total_episodes']}")
        print(f"  Total frames:   {s['total_frames']}")
        print(f"  Max abs left pos:  {s['max_abs_left_pos']:.4f}")
        print(f"  Max abs right pos: {s['max_abs_right_pos']:.4f}")
        print(f"  Outlier episodes: {s['outlier_episodes']}")
        print(f"  Outlier frames (left):  {s['outlier_frames_left']}")
        print(f"  Outlier frames (right): {s['outlier_frames_right']}")
        if s["outlier_ep_list"]:
            print(f"  Outlier episode details:")
            for ep in s["outlier_ep_list"][:50]:
                print(f"    ep={ep['ep_idx']:06d} ({ep['emb']}): "
                      f"L={ep['left_outlier_frames']}/{ep['total_frames']} "
                      f"R={ep['right_outlier_frames']}/{ep['total_frames']} "
                      f"max_L={ep['max_abs_left']:.1f} max_R={ep['max_abs_right']:.1f}")
            if len(s["outlier_ep_list"]) > 50:
                print(f"    ... and {len(s['outlier_ep_list']) - 50} more")
        print()

    out_path = Path(args.data_root) / "outlier_scan_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to {out_path}")


if __name__ == "__main__":
    main()
