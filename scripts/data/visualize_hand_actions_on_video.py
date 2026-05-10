"""Visualize 48-D hand action data projected onto EgoDex video frames.

Randomly samples episodes from a processed LeRobot dataset, reads the
48-D hand pose vectors (in camera coordinates), projects them onto the
video using camera intrinsics, and outputs annotated MP4 videos.

Usage:
    python scripts/data/visualize_hand_actions_on_video.py \
        --dataset_root /data/boqianli/liboqian_data/WAM_processed_data/Egodex_hand_pretrain_lerobot \
        --output_dir /data/boqianli/liboqian_data/WAM_processed_data/viz_hand_on_video \
        --num_episodes 5 \
        --max_frames 300 \
        --seed 42
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# EgoDex camera intrinsics (1920x1080, constant across all recordings)
INTRINSICS_1920x1080 = np.array(
    [[736.6339, 0.0, 960.0], [0.0, 736.6339, 540.0], [0.0, 0.0, 1.0]], dtype=np.float32
)

# 48-D layout:
#   Left hand:  [0:3] wrist pos, [3:9] wrist rot6d, [9:24] 5 fingertip pos (thumb/index/middle/ring/pinky)
#   Right hand: [24:27] wrist pos, [27:33] wrist rot6d, [33:48] 5 fingertip pos
LEFT_WRIST_IDX = (0, 3)
LEFT_FINGERTIPS_IDX = [(9, 12), (12, 15), (15, 18), (18, 21), (21, 24)]
RIGHT_WRIST_IDX = (24, 27)
RIGHT_FINGERTIPS_IDX = [(33, 36), (36, 39), (39, 42), (42, 45), (45, 48)]

# Colors (BGR) for visualization
COLOR_LEFT_WRIST = (0, 255, 0)       # green
COLOR_RIGHT_WRIST = (255, 0, 0)      # blue
FINGERTIP_COLORS = [
    (238, 130, 238),  # thumb  - violet
    (255, 99, 71),    # index  - tomato
    (230, 245, 250),  # middle - pale
    (173, 255, 47),   # ring   - green-yellow
    (191, 152, 0),    # pinky  - light blue (BGR)
]


def project_3d_to_2d(points_3d: np.ndarray, intrinsics: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Project Nx3 camera-frame points to Nx2 pixel coordinates."""
    z = points_3d[:, 2:3]
    valid = z.flatten() > 0.01
    uv = np.full((len(points_3d), 2), -1.0)
    if valid.any():
        pts = points_3d[valid]
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        u = fx * pts[:, 0] / pts[:, 2] + cx
        v = fy * pts[:, 1] / pts[:, 2] + cy
        uv[valid, 0] = u
        uv[valid, 1] = v
    return uv


def scale_intrinsics(intrinsics: np.ndarray, orig_w: int, orig_h: int, new_w: int, new_h: int) -> np.ndarray:
    """Scale intrinsics if video resolution differs from 1920x1080."""
    K = intrinsics.copy()
    K[0, 0] *= new_w / orig_w
    K[0, 2] *= new_w / orig_w
    K[1, 1] *= new_h / orig_h
    K[1, 2] *= new_h / orig_h
    return K


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Convert 6D continuous rotation representation to 3x3 rotation matrix.

    Following Zhou et al. "On the Continuity of Rotation Representations in Neural Networks".
    """
    a1 = rot6d[:3].astype(np.float64)
    a2 = rot6d[3:6].astype(np.float64)
    n1 = np.linalg.norm(a1)
    if n1 < 1e-8:
        return np.eye(3, dtype=np.float32)
    b1 = a1 / n1
    b2 = a2 - np.dot(b1, a2) * b1
    n2 = np.linalg.norm(b2)
    if n2 < 1e-8:
        return np.eye(3, dtype=np.float32)
    b2 = b2 / n2
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1).astype(np.float32)


def extract_keypoints(action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 6 left + 6 right 3D keypoints from a single 48-D action vector.

    Returns:
        left_pts: (6, 3) - wrist + 5 fingertips
        right_pts: (6, 3) - wrist + 5 fingertips
    """
    left_pts = np.zeros((6, 3), dtype=np.float32)
    left_pts[0] = action[LEFT_WRIST_IDX[0]:LEFT_WRIST_IDX[1]]
    for i, (s, e) in enumerate(LEFT_FINGERTIPS_IDX):
        left_pts[i + 1] = action[s:e]

    right_pts = np.zeros((6, 3), dtype=np.float32)
    right_pts[0] = action[RIGHT_WRIST_IDX[0]:RIGHT_WRIST_IDX[1]]
    for i, (s, e) in enumerate(RIGHT_FINGERTIPS_IDX):
        right_pts[i + 1] = action[s:e]

    return left_pts, right_pts


def extract_wrist_rotations(action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract left and right wrist rotation matrices from 48-D action.

    Returns:
        left_R: (3, 3) rotation matrix
        right_R: (3, 3) rotation matrix
    """
    left_rot6d = action[3:9]
    right_rot6d = action[27:33]
    return rot6d_to_matrix(left_rot6d), rot6d_to_matrix(right_rot6d)


def draw_axes_on_frame(
    frame: np.ndarray,
    wrist_3d: np.ndarray,
    R: np.ndarray,
    intrinsics: np.ndarray,
    img_w: int,
    img_h: int,
    axis_len: float = 0.04,
):
    """Draw RGB coordinate axes at the wrist position representing rotation."""
    axis_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # X=red, Y=green, Z=blue (BGR)

    wrist_2d = project_3d_to_2d(wrist_3d.reshape(1, 3), intrinsics, img_w, img_h)[0]
    if wrist_2d[0] < 0:
        return

    def in_bounds(pt):
        return 0 <= pt[0] < img_w and 0 <= pt[1] < img_h

    origin = wrist_2d.astype(int)
    if not in_bounds(origin):
        return

    for i in range(3):
        endpoint_3d = wrist_3d + R[:, i] * axis_len
        endpoint_2d = project_3d_to_2d(endpoint_3d.reshape(1, 3), intrinsics, img_w, img_h)[0]
        if endpoint_2d[0] < 0:
            continue
        ep = endpoint_2d.astype(int)
        if in_bounds(ep):
            cv2.line(frame, tuple(origin), tuple(ep), axis_colors[i], 3, cv2.LINE_AA)


def draw_hand_on_frame(
    frame: np.ndarray, pts_2d: np.ndarray, wrist_color: tuple, is_valid: np.ndarray
):
    """Draw wrist and fingertip points with connections on a frame."""
    h, w = frame.shape[:2]

    def in_bounds(pt):
        return 0 <= pt[0] < w and 0 <= pt[1] < h

    wrist_pt = pts_2d[0].astype(int)

    # Draw connections from wrist to each fingertip
    for i in range(5):
        tip_pt = pts_2d[i + 1].astype(int)
        if is_valid[0] and is_valid[i + 1] and in_bounds(wrist_pt) and in_bounds(tip_pt):
            cv2.line(frame, tuple(wrist_pt), tuple(tip_pt), FINGERTIP_COLORS[i], 2, cv2.LINE_AA)

    # Draw fingertip circles
    for i in range(5):
        tip_pt = pts_2d[i + 1].astype(int)
        if is_valid[i + 1] and in_bounds(tip_pt):
            cv2.circle(frame, tuple(tip_pt), 6, FINGERTIP_COLORS[i], -1, cv2.LINE_AA)

    # Draw wrist circle (larger)
    if is_valid[0] and in_bounds(wrist_pt):
        cv2.circle(frame, tuple(wrist_pt), 8, wrist_color, -1, cv2.LINE_AA)


def process_episode(
    dataset_root: Path,
    episode_idx: int,
    output_dir: Path,
    max_frames: int,
    intrinsics: np.ndarray,
):
    """Process a single episode: overlay hand keypoints on video and save."""
    chunk_size = 1000
    chunk_idx = episode_idx // chunk_size

    parquet_path = dataset_root / f"data/chunk-{chunk_idx:03d}/episode_{episode_idx:06d}.parquet"
    video_path = (
        dataset_root / f"videos/chunk-{chunk_idx:03d}/observation.images.front/episode_{episode_idx:06d}.mp4"
    )

    if not parquet_path.exists():
        print(f"  [skip] parquet not found: {parquet_path}")
        return
    if not video_path.exists():
        # Follow symlink
        if video_path.is_symlink():
            target = video_path.resolve()
            if not target.exists():
                print(f"  [skip] video symlink broken: {video_path} -> {target}")
                return
        else:
            print(f"  [skip] video not found: {video_path}")
            return

    df = pd.read_parquet(parquet_path)
    actions = np.array(df["action"].tolist(), dtype=np.float32)
    num_frames = len(actions)

    cap = cv2.VideoCapture(str(video_path.resolve()))
    if not cap.isOpened():
        print(f"  [skip] cannot open video: {video_path}")
        return

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Scale intrinsics if resolution differs
    K = scale_intrinsics(intrinsics, 1920, 1080, vid_w, vid_h)

    frames_to_process = min(num_frames, max_frames, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    out_path = output_dir / f"episode_{episode_idx:06d}_hand_viz.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, vid_fps, (vid_w, vid_h))

    for frame_idx in range(frames_to_process):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx < len(actions):
            action = actions[frame_idx]
            left_pts_3d, right_pts_3d = extract_keypoints(action)
            left_R, right_R = extract_wrist_rotations(action)

            # Check if hand data is all zeros (missing hand)
            left_nonzero = np.any(np.abs(left_pts_3d) > 1e-6, axis=1)
            right_nonzero = np.any(np.abs(right_pts_3d) > 1e-6, axis=1)

            if left_nonzero.any():
                left_2d = project_3d_to_2d(left_pts_3d, K, vid_w, vid_h)
                left_valid = left_nonzero & (left_2d[:, 0] >= 0)
                draw_hand_on_frame(frame, left_2d, COLOR_LEFT_WRIST, left_valid)
                # Draw rotation axes at left wrist
                if left_nonzero[0] and np.any(np.abs(action[3:9]) > 1e-6):
                    draw_axes_on_frame(frame, left_pts_3d[0], left_R, K, vid_w, vid_h)

            if right_nonzero.any():
                right_2d = project_3d_to_2d(right_pts_3d, K, vid_w, vid_h)
                right_valid = right_nonzero & (right_2d[:, 0] >= 0)
                draw_hand_on_frame(frame, right_2d, COLOR_RIGHT_WRIST, right_valid)
                # Draw rotation axes at right wrist
                if right_nonzero[0] and np.any(np.abs(action[27:33]) > 1e-6):
                    draw_axes_on_frame(frame, right_pts_3d[0], right_R, K, vid_w, vid_h)

        # Add frame info text
        cv2.putText(
            frame,
            f"ep={episode_idx} f={frame_idx}/{frames_to_process}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        writer.write(frame)

    cap.release()
    writer.release()
    print(f"  [done] {out_path.name} ({frames_to_process} frames, {vid_w}x{vid_h})")


def main():
    parser = argparse.ArgumentParser(description="Visualize 48-D hand actions projected onto video.")
    parser.add_argument(
        "--dataset_root",
        type=str,
        required=True,
        help="Path to the LeRobot dataset root (with data/ and videos/ subdirs).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save output visualization MP4s.",
    )
    parser.add_argument("--num_episodes", type=int, default=5, help="Number of episodes to sample.")
    parser.add_argument("--max_frames", type=int, default=300, help="Max frames per episode to render.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for episode sampling.")
    parser.add_argument(
        "--episode_ids",
        type=int,
        nargs="*",
        default=None,
        help="Specific episode IDs to visualize (overrides random sampling).",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    info_path = dataset_root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"info.json not found at {info_path}")

    with open(info_path) as f:
        info = json.load(f)
    total_episodes = info["total_episodes"]
    chunk_size = info.get("chunks_size", 1000)

    print(f"Dataset: {dataset_root}")
    print(f"Total episodes: {total_episodes}")
    print(f"Output dir: {output_dir}")

    # Select episodes
    if args.episode_ids is not None:
        episode_ids = args.episode_ids
    else:
        random.seed(args.seed)
        episode_ids = sorted(random.sample(range(total_episodes), min(args.num_episodes, total_episodes)))

    print(f"Selected episodes: {episode_ids}")
    print()

    intrinsics = INTRINSICS_1920x1080

    for ep_id in episode_ids:
        print(f"Processing episode {ep_id}...")
        process_episode(dataset_root, ep_id, output_dir, args.max_frames, intrinsics)

    print(f"\nAll done! Visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
