#!/usr/bin/env python3
"""Check raw rot6d for known Scale outlier episodes directly from zarr.

Only checks specific episode indices - no full scan needed.
Detects outlier frames from zarr keypoints (not parquet), so works
even after parquets have been fixed.
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

INDEX_JSONL = Path("/mnt/beegfs/datasets/boqianli/liboqian_data/code/DreamZero-private/data/egoverse/index/egoverse_index_480.jsonl")
MANIFEST_DIR = Path("/mnt/beegfs/datasets/boqianli/liboqian_data/code/DreamZero-private/data/egoverse/manifests/hand_action_shards")

TARGET_EPISODES = [5078, 7099, 14155]
THRESHOLD = 2.0


def quat_wxyz_to_rotmat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], axis=-1),
        np.stack([2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], axis=-1),
        np.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], axis=-1),
    ], axis=-2)


def rotmat_to_rot6d(R):
    return np.concatenate([R[..., :3, 0], R[..., :3, 1]], axis=-1)


def build_episode_map():
    """Build reverse index, only keep target episodes."""
    records = []
    with open(INDEX_JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            records.append(rec)

    manifest_uids = set()
    for fp in sorted(MANIFEST_DIR.glob("shard_*.parquet")):
        if fp.stat().st_size == 0:
            continue
        t = pq.read_table(fp, columns=["episode_uid"])
        manifest_uids.update(set(t.column("episode_uid").to_pylist()))

    target_set = set(TARGET_EPISODES)
    mapping = {}
    episode_idx = 0
    for rec in records:
        uid = rec["episode_uid"]
        if rec.get("num_frames", 0) < 50:
            continue
        if not rec.get("has_front_camera", False):
            continue
        if uid not in manifest_uids:
            continue
        if episode_idx in target_set:
            mapping[episode_idx] = {
                "embodiment": rec.get("embodiment", ""),
                "episode_dir": rec["episode_dir"],
                "episode_uid": uid,
            }
        episode_idx += 1
    return mapping


def check_episode(ep_idx, info):
    import zarr

    episode_dir = info["episode_dir"]
    group = zarr.open_group(episode_dir, mode="r")

    zarr_json_path = Path(episode_dir) / "zarr.json"
    if zarr_json_path.exists():
        meta = json.loads(zarr_json_path.read_text())
        num_frames = int(meta.get("attributes", {}).get("total_frames", -1))
    else:
        num_frames = -1

    head_pose = np.array(group["obs_head_pose"][:num_frames], dtype=np.float64)
    N = head_pose.shape[0]
    R_h2w = quat_wxyz_to_rotmat(head_pose[:, 3:7])
    R_w2h = np.transpose(R_h2w, (0, 2, 1))
    t_h2w = head_pose[:, :3]
    t_w2h = -np.einsum("nij,nj->ni", R_w2h, t_h2w)

    for hand, wrist_key, kp_key in [
        ("LEFT", "left.obs_wrist_pose", "left.obs_keypoints"),
        ("RIGHT", "right.obs_wrist_pose", "right.obs_keypoints"),
    ]:
        if kp_key not in group:
            print(f"  {hand}: no keypoints array, skip")
            continue
        if wrist_key not in group:
            print(f"  {hand}: no wrist_pose array, skip")
            continue

        kp_raw = np.array(group[kp_key][:num_frames], dtype=np.float64)
        wp_raw = np.array(group[wrist_key][:num_frames], dtype=np.float64)

        # Detect missing (all-zero kp) vs outlier vs normal
        kp_all_zero = np.all(kp_raw == 0.0, axis=1)
        kp_3d = kp_raw.reshape(N, 21, 3)

        # Transform wrist to head frame
        wrist_pos_head = np.einsum("nij,nj->ni", R_w2h, wp_raw[:, :3]) + t_w2h
        wrist_pos_abs_max = np.max(np.abs(wrist_pos_head), axis=1)

        # Transform keypoints to head frame and check distance
        kp_head_all = np.einsum("nij,nkj->nki", R_w2h, kp_3d) + t_w2h[:, np.newaxis, :]
        kp_abs_max = np.max(np.abs(kp_head_all.reshape(N, -1)), axis=1)

        outlier_mask = (~kp_all_zero) & (kp_abs_max > THRESHOLD)
        normal_mask = (~kp_all_zero) & (kp_abs_max <= THRESHOLD)
        missing_mask = kp_all_zero

        n_outlier = int(np.sum(outlier_mask))
        n_normal = int(np.sum(normal_mask))
        n_missing = int(np.sum(missing_mask))

        print(f"\n  {hand} hand: {N} frames total — {n_normal} normal, {n_outlier} outlier, {n_missing} missing")

        if n_outlier == 0:
            continue

        outlier_idxs = np.where(outlier_mask)[0]

        # Compute raw rot6d for ALL frames (before any fix)
        R_wrist_world = quat_wxyz_to_rotmat(wp_raw[:, 3:7])
        R_wrist_head = np.einsum("nij,njk->nik", R_w2h, R_wrist_world)
        raw_rot6d = rotmat_to_rot6d(R_wrist_head).astype(np.float64)

        # Stats: rot6d abs max for outlier vs normal frames
        if n_outlier > 0:
            outlier_rot6d_absmax = np.max(np.abs(raw_rot6d[outlier_mask]))
            outlier_rot6d_abs_per_frame = np.max(np.abs(raw_rot6d[outlier_mask]), axis=1)
            n_rot_anomalous = int(np.sum(outlier_rot6d_abs_per_frame > 1.0))
            print(f"  Outlier frames rot6d: abs_max={outlier_rot6d_absmax:.4f}, "
                  f"frames with rot6d abs>1: {n_rot_anomalous}/{n_outlier}")

        if n_normal > 0:
            normal_rot6d_absmax = np.max(np.abs(raw_rot6d[normal_mask]))
            print(f"  Normal  frames rot6d: abs_max={normal_rot6d_absmax:.4f}")

        # Show details for up to 3 outlier frames + 1 normal
        for i, idx in enumerate(outlier_idxs[:3]):
            wp = wp_raw[idx]
            qnorm = np.linalg.norm(wp[3:7])
            r6 = raw_rot6d[idx]
            print(f"\n    [Outlier] frame {idx}: kp_abs_max={kp_abs_max[idx]:.1f}m, "
                  f"wrist_pos_head={wrist_pos_head[idx].round(2)}")
            print(f"      zarr quat_wxyz={wp[3:7].round(6)}, quat_norm={qnorm:.6f}")
            print(f"      raw rot6d={r6.round(6)}, abs_max={np.abs(r6).max():.6f}")

        normal_idxs = np.where(normal_mask)[0]
        if len(normal_idxs) > 0:
            idx = normal_idxs[len(normal_idxs) // 2]
            wp = wp_raw[idx]
            qnorm = np.linalg.norm(wp[3:7])
            r6 = raw_rot6d[idx]
            print(f"\n    [Normal] frame {idx}: kp_abs_max={kp_abs_max[idx]:.2f}m, "
                  f"wrist_pos_head={wrist_pos_head[idx].round(4)}")
            print(f"      zarr quat_wxyz={wp[3:7].round(6)}, quat_norm={qnorm:.6f}")
            print(f"      raw rot6d={r6.round(6)}, abs_max={np.abs(r6).max():.6f}")


def main():
    print(f"Building reverse index for episodes {TARGET_EPISODES} ...", flush=True)
    ep_map = build_episode_map()
    print(f"  Found {len(ep_map)} target episodes\n", flush=True)

    for ep_idx in TARGET_EPISODES:
        info = ep_map.get(ep_idx)
        if info is None:
            print(f"Episode {ep_idx}: NOT FOUND in index")
            continue
        print(f"{'='*70}", flush=True)
        print(f"Episode {ep_idx} ({info['embodiment']})", flush=True)
        print(f"  zarr: {info['episode_dir']}", flush=True)
        check_episode(ep_idx, info)
        print(flush=True)


if __name__ == "__main__":
    main()
