"""Side-by-side comparison: EgoDex original HDF5 hand annotations vs processed LeRobot 48-D actions.

Left panel:  hand keypoints projected from the *original* HDF5 transforms (world→camera on the fly).
Right panel: hand keypoints projected from the *processed* LeRobot 48-D action vectors.

Both use the same video frames and camera intrinsics.  If the processing pipeline
is correct, the two panels should look identical.

Usage:
    python scripts/data/compare_hand_viz_original_vs_lerobot.py \
        --dataset_root /data/boqianli/liboqian_data/WAM_processed_data/Egodex_hand_pretrain_lerobot \
        --index_jsonl data/egodex/index/egodex_index.jsonl \
        --output_dir /data/boqianli/liboqian_data/WAM_processed_data/egodex_compare_viz \
        --num_episodes 50 \
        --max_frames 200 \
        --seed 42
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

INTRINSICS_1920x1080 = np.array(
    [[736.6339, 0.0, 960.0], [0.0, 736.6339, 540.0], [0.0, 0.0, 1.0]], dtype=np.float32
)

LEFT_WRIST_IDX = (0, 3)
LEFT_FINGERTIPS_IDX = [(9, 12), (12, 15), (15, 18), (18, 21), (21, 24)]
RIGHT_WRIST_IDX = (24, 27)
RIGHT_FINGERTIPS_IDX = [(33, 36), (36, 39), (39, 42), (42, 45), (45, 48)]

COLOR_LEFT_WRIST = (0, 255, 0)
COLOR_RIGHT_WRIST = (255, 0, 0)
FINGERTIP_COLORS = [
    (238, 130, 238),
    (255, 99, 71),
    (230, 245, 250),
    (173, 255, 47),
    (191, 152, 0),
]

LEFT_FINGERTIP_KEYS = [
    "leftThumbTip", "leftIndexFingerTip", "leftMiddleFingerTip",
    "leftRingFingerTip", "leftLittleFingerTip",
]
RIGHT_FINGERTIP_KEYS = [
    "rightThumbTip", "rightIndexFingerTip", "rightMiddleFingerTip",
    "rightRingFingerTip", "rightLittleFingerTip",
]


def project_3d_to_2d(points_3d, intrinsics, img_w, img_h):
    z = points_3d[:, 2:3]
    valid = z.flatten() > 0.01
    uv = np.full((len(points_3d), 2), -1.0)
    if valid.any():
        pts = points_3d[valid]
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        uv[valid, 0] = fx * pts[:, 0] / pts[:, 2] + cx
        uv[valid, 1] = fy * pts[:, 1] / pts[:, 2] + cy
    return uv


def scale_intrinsics(intrinsics, orig_w, orig_h, new_w, new_h):
    K = intrinsics.copy()
    K[0, 0] *= new_w / orig_w
    K[0, 2] *= new_w / orig_w
    K[1, 1] *= new_h / orig_h
    K[1, 2] *= new_h / orig_h
    return K


def extract_keypoints_from_action(action):
    left_pts = np.zeros((6, 3), dtype=np.float32)
    left_pts[0] = action[LEFT_WRIST_IDX[0]:LEFT_WRIST_IDX[1]]
    for i, (s, e) in enumerate(LEFT_FINGERTIPS_IDX):
        left_pts[i + 1] = action[s:e]
    right_pts = np.zeros((6, 3), dtype=np.float32)
    right_pts[0] = action[RIGHT_WRIST_IDX[0]:RIGHT_WRIST_IDX[1]]
    for i, (s, e) in enumerate(RIGHT_FINGERTIPS_IDX):
        right_pts[i + 1] = action[s:e]
    return left_pts, right_pts


def extract_keypoints_from_hdf5_frame(tf, frame_idx, R_w2c, t_w2c):
    """Extract 6 left + 6 right 3D keypoints in camera frame from HDF5 transforms."""
    def pos_in_cam(key):
        T = np.array(tf[key][frame_idx], dtype=np.float64)
        p_world = T[:3, 3]
        return (R_w2c @ p_world + t_w2c).astype(np.float32)

    left_pts = np.zeros((6, 3), dtype=np.float32)
    right_pts = np.zeros((6, 3), dtype=np.float32)

    if "leftHand" in tf:
        left_pts[0] = pos_in_cam("leftHand")
        for i, key in enumerate(LEFT_FINGERTIP_KEYS):
            if key in tf:
                left_pts[i + 1] = pos_in_cam(key)

    if "rightHand" in tf:
        right_pts[0] = pos_in_cam("rightHand")
        for i, key in enumerate(RIGHT_FINGERTIP_KEYS):
            if key in tf:
                right_pts[i + 1] = pos_in_cam(key)

    return left_pts, right_pts


def draw_hand_on_frame(frame, pts_2d, wrist_color, is_valid):
    h, w = frame.shape[:2]
    def in_bounds(pt):
        return 0 <= pt[0] < w and 0 <= pt[1] < h

    wrist_pt = pts_2d[0].astype(int)
    for i in range(5):
        tip_pt = pts_2d[i + 1].astype(int)
        if is_valid[0] and is_valid[i + 1] and in_bounds(wrist_pt) and in_bounds(tip_pt):
            cv2.line(frame, tuple(wrist_pt), tuple(tip_pt), FINGERTIP_COLORS[i], 2, cv2.LINE_AA)
    for i in range(5):
        tip_pt = pts_2d[i + 1].astype(int)
        if is_valid[i + 1] and in_bounds(tip_pt):
            cv2.circle(frame, tuple(tip_pt), 6, FINGERTIP_COLORS[i], -1, cv2.LINE_AA)
    if is_valid[0] and in_bounds(wrist_pt):
        cv2.circle(frame, tuple(wrist_pt), 8, wrist_color, -1, cv2.LINE_AA)


def draw_keypoints(frame, left_pts_3d, right_pts_3d, K, w, h):
    if np.any(np.abs(left_pts_3d) > 1e-6):
        left_2d = project_3d_to_2d(left_pts_3d, K, w, h)
        left_nonzero = np.any(np.abs(left_pts_3d) > 1e-6, axis=1)
        left_valid = left_nonzero & (left_2d[:, 0] >= 0)
        draw_hand_on_frame(frame, left_2d, COLOR_LEFT_WRIST, left_valid)
    if np.any(np.abs(right_pts_3d) > 1e-6):
        right_2d = project_3d_to_2d(right_pts_3d, K, w, h)
        right_nonzero = np.any(np.abs(right_pts_3d) > 1e-6, axis=1)
        right_valid = right_nonzero & (right_2d[:, 0] >= 0)
        draw_hand_on_frame(frame, right_2d, COLOR_RIGHT_WRIST, right_valid)


def build_uid_to_idx_map(index_path):
    """Replicate the deterministic episode_idx assignment from the convert script."""
    uid_to_idx = {}
    with open(index_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0 or n < 50:
                continue
            if not rec.get("mp4_exists", False):
                continue
            ep_uid = str(rec["episode_uid"])
            if ep_uid not in uid_to_idx:
                uid_to_idx[ep_uid] = len(uid_to_idx)
    return uid_to_idx


def load_index_records(index_path):
    records = {}
    with open(index_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            records[str(rec["episode_uid"])] = rec
    return records


def process_episode(dataset_root, episode_idx, hdf5_path, output_dir, max_frames, intrinsics):
    chunk_size = 1000
    chunk_idx = episode_idx // chunk_size

    parquet_path = dataset_root / f"data/chunk-{chunk_idx:03d}/episode_{episode_idx:06d}.parquet"
    video_path = dataset_root / f"videos/chunk-{chunk_idx:03d}/observation.images.front/episode_{episode_idx:06d}.mp4"

    if not parquet_path.exists():
        print(f"  [skip] parquet not found: {parquet_path}")
        return
    if not video_path.exists() and not video_path.is_symlink():
        print(f"  [skip] video not found: {video_path}")
        return

    df = pd.read_parquet(parquet_path)
    actions = np.array(df["action"].tolist(), dtype=np.float32)

    try:
        h5 = h5py.File(hdf5_path, "r")
        tf = h5["transforms"]
        T_cam = np.array(tf["camera"], dtype=np.float64)
    except Exception as e:
        print(f"  [skip] cannot read HDF5: {e}")
        return

    cap = cv2.VideoCapture(str(video_path.resolve()))
    if not cap.isOpened():
        print(f"  [skip] cannot open video")
        h5.close()
        return

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    K = scale_intrinsics(intrinsics, 1920, 1080, vid_w, vid_h)

    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_action = len(actions)
    n_hdf5 = T_cam.shape[0]
    frames_to_process = min(n_video, n_action, n_hdf5, max_frames)

    T_w2c = np.linalg.inv(T_cam)
    R_w2c_all = T_w2c[:, :3, :3]
    t_w2c_all = T_w2c[:, :3, 3]

    panel_w = vid_w
    panel_h = vid_h
    out_w = panel_w * 2
    out_h = panel_h

    out_path = output_dir / f"episode_{episode_idx:06d}_compare.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, vid_fps, (out_w, out_h))

    for fi in range(frames_to_process):
        ret, frame = cap.read()
        if not ret:
            break

        frame_left = frame.copy()
        frame_right = frame.copy()

        # Left panel: from original HDF5
        R_w2c = R_w2c_all[fi]
        t_w2c = t_w2c_all[fi]
        left_orig, right_orig = extract_keypoints_from_hdf5_frame(tf, fi, R_w2c, t_w2c)
        draw_keypoints(frame_left, left_orig, right_orig, K, vid_w, vid_h)

        # Right panel: from processed LeRobot 48-D action
        action = actions[fi]
        left_proc, right_proc = extract_keypoints_from_action(action)
        draw_keypoints(frame_right, left_proc, right_proc, K, vid_w, vid_h)

        # Labels
        cv2.putText(frame_left, "Original HDF5", (10, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame_right, "Processed LeRobot", (10, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame_left, f"ep={episode_idx} f={fi}/{frames_to_process}", (10, 65),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        combined = np.hstack([frame_left, frame_right])
        writer.write(combined)

    cap.release()
    writer.release()
    h5.close()
    print(f"  [done] {out_path.name} ({frames_to_process} frames, {out_w}x{out_h})")


def main():
    parser = argparse.ArgumentParser(description="Compare original HDF5 vs processed LeRobot hand annotations.")
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--index_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--max_frames", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episode_ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Building episode_uid <-> episode_idx mapping...", flush=True)
    uid_to_idx = build_uid_to_idx_map(Path(args.index_jsonl))
    idx_to_uid = {v: k for k, v in uid_to_idx.items()}
    total_episodes = len(uid_to_idx)
    print(f"Total episodes: {total_episodes}", flush=True)

    index_records = load_index_records(Path(args.index_jsonl))

    if args.episode_ids is not None:
        episode_ids = args.episode_ids
    else:
        random.seed(args.seed)
        episode_ids = sorted(random.sample(range(total_episodes), min(args.num_episodes, total_episodes)))

    print(f"Selected {len(episode_ids)} episodes", flush=True)
    print()

    for ep_idx in episode_ids:
        ep_uid = idx_to_uid.get(ep_idx)
        if ep_uid is None:
            print(f"  [skip] episode_idx {ep_idx} not in mapping")
            continue
        rec = index_records.get(ep_uid)
        if rec is None:
            print(f"  [skip] episode_uid {ep_uid} not in index")
            continue
        hdf5_path = rec["hdf5_path"]
        if not Path(hdf5_path).exists():
            print(f"  [skip] HDF5 not found: {hdf5_path}")
            continue

        print(f"Processing episode {ep_idx} (uid={ep_uid})...", flush=True)
        process_episode(dataset_root, ep_idx, hdf5_path, output_dir, args.max_frames, INTRINSICS_1920x1080)

    print(f"\nAll done! Comparisons saved to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
