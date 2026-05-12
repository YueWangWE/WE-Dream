#!/usr/bin/env python3
"""Stratified random sampling: raw wrist rot6d in head frame from EgoVerse zarr.

Uses the same world→head + quat→rot6d path as extract_egoverse_hand_actions.py.
Reports per-embodiment max |rot6d| and any violations > 1.0 (+ tol).

Requires zarr v3 (e.g. conda env ``emimic``).

Example::

    mnt/beegfs/boqianli/miniconda3/envs/emimic/bin/python \\
        scripts/data/sample_raw_rot6d_sanity.py \\
        --index_jsonl data/egoverse/index/egoverse_index.jsonl \\
        --episodes_per_emb 30 \\
        --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SKIP_EMBODIMENTS = {"eva_bimanual", "eva_right_arm", "eva_left_arm"}


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[..., :3, 0], R[..., :3, 1]], axis=-1)


def load_index(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            emb = rec.get("embodiment", "") or ""
            if emb in SKIP_EMBODIMENTS:
                continue
            if not rec.get("episode_dir"):
                continue
            if int(rec.get("num_frames", 0) or 0) < 1:
                continue
            rows.append(rec)
    return rows


def zarr_total_frames(episode_dir: Path) -> int:
    zpath = episode_dir / "zarr.json"
    if zpath.exists():
        meta = json.loads(zpath.read_text())
        return int(meta.get("attributes", {}).get("total_frames", -1))
    return -1


def process_episode(episode_dir: str) -> dict[str, Any]:
    import zarr

    out: dict[str, Any] = {
        "left": {"n_valid": 0, "max_abs": 0.0, "n_bad": 0, "n_nan": 0},
        "right": {"n_valid": 0, "max_abs": 0.0, "n_bad": 0, "n_nan": 0},
        "error": "",
    }
    p = Path(episode_dir)
    try:
        group = zarr.open_group(str(p), mode="r")
    except Exception as e:
        out["error"] = str(e)
        return out

    nf = zarr_total_frames(p)
    if nf <= 0:
        if "obs_head_pose" not in group:
            out["error"] = "no total_frames and no head_pose"
            return out
        nf = int(group["obs_head_pose"].shape[0])

    head_pose = np.asarray(group["obs_head_pose"][:nf], dtype=np.float64)

    for side, key in [("left", "left.obs_wrist_pose"), ("right", "right.obs_wrist_pose")]:
        if key not in group:
            continue
        wp = np.asarray(group[key][:nf], dtype=np.float64)
        if wp.shape[0] != nf:
            out["error"] = f"{key} length mismatch"
            return out

        valid = np.any(wp != 0.0, axis=1) & (np.linalg.norm(wp[:, 3:7], axis=1) > 1e-6)
        if not np.any(valid):
            continue

        R_h2w = quat_wxyz_to_rotmat(head_pose[valid, 3:7])
        R_w2h = np.transpose(R_h2w, (0, 2, 1))
        q = wp[valid, 3:7]
        R_w = quat_wxyz_to_rotmat(q)
        R_h = np.einsum("nij,njk->nik", R_w2h, R_w)
        rot6d = rotmat_to_rot6d(R_h)
        abs_r = np.abs(rot6d)
        mx = float(np.max(abs_r)) if abs_r.size else 0.0
        tol = 1.0 + 1e-6
        n_bad = int(np.sum(np.max(abs_r, axis=-1) > tol))
        n_nan = int(np.sum(~np.isfinite(rot6d)))
        out[side]["n_valid"] = int(np.sum(valid))
        out[side]["max_abs"] = mx
        out[side]["n_bad"] = n_bad
        out[side]["n_nan"] = n_nan

    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Sample raw rot6d sanity from EgoVerse zarr.")
    p.add_argument("--index_jsonl", type=Path, required=True)
    p.add_argument("--episodes_per_emb", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    try:
        import zarr  # noqa: F401
    except ImportError:
        print("ERROR: need zarr (use e.g. emimic env).", file=sys.stderr)
        sys.exit(1)

    rows = load_index(args.index_jsonl)
    by_emb: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_emb[str(r.get("embodiment", ""))].append(r)

    rng = random.Random(args.seed)

    print(f"Indexed episodes (non-eva): {len(rows)}")
    print(f"Embodiments: {len(by_emb)}")
    for emb in sorted(by_emb.keys(), key=lambda e: (-len(by_emb[e]), e)):
        print(f"  {emb}: {len(by_emb[emb])}")
    print(f"\nSampling up to {args.episodes_per_emb} episodes per embodiment (seed={args.seed})\n")

    grand_max = 0.0
    any_violation = False

    for emb in sorted(by_emb.keys()):
        pool = by_emb[emb][:]
        rng.shuffle(pool)
        pick = pool[: args.episodes_per_emb]
        n_ep = len(pick)
        stat_max: list[float] = []
        tot_valid_l = tot_valid_r = 0
        bad_l = bad_r = nan_l = nan_r = 0

        for rec in pick:
            res = process_episode(rec["episode_dir"])
            if res["error"]:
                print(f"  [{emb}] ERR {res['error']}: {rec['episode_dir']}")
                continue
            for side in ("left", "right"):
                s = res[side]
                if s["n_valid"] == 0:
                    continue
                stat_max.append(s["max_abs"])
                grand_max = max(grand_max, s["max_abs"])
                if side == "left":
                    tot_valid_l += s["n_valid"]
                    bad_l += s["n_bad"]
                    nan_l += s["n_nan"]
                else:
                    tot_valid_r += s["n_valid"]
                    bad_r += s["n_bad"]
                    nan_r += s["n_nan"]
                if s["n_bad"] > 0 or s["n_nan"] > 0:
                    any_violation = True
                    print(
                        f"  [{emb}] VIOLATION {side}: max_abs={s['max_abs']:.6g} "
                        f"n_bad>{1.0+1e-6}: {s['n_bad']} nan={s['n_nan']} — {rec['episode_dir']}"
                    )

        smax = max(stat_max) if stat_max else 0.0
        print(
            f"--- {emb} ({n_ep} episodes) ---\n"
            f"  sampled max |rot6d| over valid wrist frames: {smax:.8f}\n"
            f"  valid frames L/R: {tot_valid_l} / {tot_valid_r}\n"
            f"  violations (|component|>1+1e-6): L={bad_l} R={bad_r}\n"
            f"  non-finite rot6d: L={nan_l} R={nan_r}\n"
        )

    print(f"GLOBAL max |rot6d| in this sample: {grand_max:.8f}")
    print("PASS: no |rot6d|>1+1e-6 and no NaN in sampled episodes." if not any_violation else "DONE: violations printed above.")


if __name__ == "__main__":
    main()
