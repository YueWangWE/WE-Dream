"""Visualize 48-D hand action data projected onto EgoVerse video frames.

After extraction via extract_egoverse_hand_actions.py, the 48-D actions are
already in each embodiment's RGB camera coordinate frame (obs_head_pose
encodes the camera pose for all three embodiments). Only per-embodiment
camera intrinsics differ; no additional coordinate transform is needed.

Supported embodiments:
  - MECKA_BIMANUAL (640x360): MECKA intrinsics
  - aria_* (640x480): ARIA intrinsics
  - scale (640x480): SCALE intrinsics

Usage:
    # 360p (MECKA_BIMANUAL) dataset
    python scripts/data/visualize_egoverse_hand_actions_on_video.py \\
        --dataset_root data/egoverse_hand_pretrain_lerobot_360 \\
        --embodiment mecka \\
        --output_dir data/egoverse_hand_viz_360 \\
        --num_episodes 5

    # 480p (aria) dataset
    python scripts/data/visualize_egoverse_hand_actions_on_video.py \\
        --dataset_root data/egoverse_hand_pretrain_lerobot_480 \\
        --embodiment aria \\
        --output_dir data/egoverse_hand_viz_480 \\
        --num_episodes 5

    # Specify episode IDs
    python scripts/data/visualize_egoverse_hand_actions_on_video.py \\
        --dataset_root data/egoverse_hand_pretrain_lerobot_360 \\
        --embodiment mecka \\
        --output_dir data/egoverse_hand_viz_360 \\
        --episode_ids 0 100 500 1000
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Per-embodiment camera intrinsics (3x3, at native video resolution)
# Source: EgoVerse/egomimic/utils/egomimicUtils.py
# ---------------------------------------------------------------------------

# Aria glasses: 640x480
ARIA_INTRINSICS = np.array(
    [[266.50860444, 0.0, 320.0],
     [0.0, 266.50860444, 240.0],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
ARIA_RESOLUTION = (640, 480)

# MECKA robot: original 1920x1080 scaled to 640x360
_w0, _h0 = 1920.0, 1080.0
_fx0, _fy0 = 752.4707352849115, 753.0015979987369
_cx0, _cy0 = 961.8249427694457, 553.245895705989
_sx, _sy = 640.0 / _w0, 360.0 / _h0
MECKA_INTRINSICS = np.array(
    [[_fx0 * _sx, 0.0, _cx0 * _sx],
     [0.0, _fy0 * _sy, _cy0 * _sy],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
MECKA_RESOLUTION = (640, 360)

# Scale embodiment: 640x480
# Per-episode intrinsics vary (different camera rigs); using mean across 50 episodes.
# Original egomimicUtils.py values (fx=214.134) were ~23% too large.
SCALE_INTRINSICS = np.array(
    [[174.427, 0.0, 326.449],
     [0.0, 209.313, 260.790],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
SCALE_RESOLUTION = (640, 480)

# ---------------------------------------------------------------------------
# All three embodiments' obs_head_pose already represents the RGB camera pose
# in SLAM world frame (MECKA via R_fix remap, Aria via device→rgb chain,
# Scale via left_rectified camera pose). After our extraction transforms
# world→head, the 48-D actions are directly in the camera coordinate frame
# (+X right, +Y down, +Z forward). No additional transform is needed.
# ---------------------------------------------------------------------------

EMBODIMENT_CONFIGS = {
    "mecka": {
        "intrinsics": MECKA_INTRINSICS,
        "resolution": MECKA_RESOLUTION,
    },
    "aria": {
        "intrinsics": ARIA_INTRINSICS,
        "resolution": ARIA_RESOLUTION,
    },
    "scale": {
        "intrinsics": SCALE_INTRINSICS,
        "resolution": SCALE_RESOLUTION,
    },
}

# ---------------------------------------------------------------------------
# 48-D action layout (identical to EgoDex)
# ---------------------------------------------------------------------------
LEFT_WRIST_IDX = (0, 3)
LEFT_FINGERTIPS_IDX = [(9, 12), (12, 15), (15, 18), (18, 21), (21, 24)]
RIGHT_WRIST_IDX = (24, 27)
RIGHT_FINGERTIPS_IDX = [(33, 36), (36, 39), (39, 42), (42, 45), (45, 48)]

COLOR_LEFT_WRIST = (0, 255, 0)       # green
COLOR_RIGHT_WRIST = (255, 0, 0)      # blue
FINGERTIP_COLORS = [
    (238, 130, 238),  # thumb  - violet
    (255, 99, 71),    # index  - tomato
    (230, 245, 250),  # middle - pale
    (173, 255, 47),   # ring   - green-yellow
    (191, 152, 0),    # pinky  - light blue (BGR)
]


# ---------------------------------------------------------------------------
# Projection & drawing helpers
# ---------------------------------------------------------------------------

def project_3d_to_2d(points_3d: np.ndarray, intrinsics: np.ndarray,
                     img_w: int, img_h: int) -> np.ndarray:
    """Project Nx3 camera-frame points to Nx2 pixel coordinates."""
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


def scale_intrinsics(intrinsics: np.ndarray, ref_w: int, ref_h: int,
                     new_w: int, new_h: int) -> np.ndarray:
    """Scale intrinsics when actual video resolution differs from reference."""
    K = intrinsics.copy()
    K[0, 0] *= new_w / ref_w
    K[0, 2] *= new_w / ref_w
    K[1, 1] *= new_h / ref_h
    K[1, 2] *= new_h / ref_h
    return K


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """6D continuous rotation → 3x3 rotation matrix (Zhou et al., CVPR 2019)."""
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
    """Extract 6 left + 6 right 3D keypoints from a single 48-D action vector."""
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
    """Extract left and right wrist rotation matrices from 48-D action."""
    return rot6d_to_matrix(action[3:9]), rot6d_to_matrix(action[27:33])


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
    axis_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]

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


# ---------------------------------------------------------------------------
# Episode processing
# ---------------------------------------------------------------------------

def process_episode(
    dataset_root: Path,
    episode_idx: int,
    output_dir: Path,
    max_frames: int,
    intrinsics: np.ndarray,
    ref_resolution: tuple[int, int],
    embodiment_name: str,
):
    """Process a single episode: overlay hand keypoints on video and save."""
    chunk_idx = episode_idx // 1000

    parquet_path = dataset_root / f"data/chunk-{chunk_idx:03d}/episode_{episode_idx:06d}.parquet"
    video_path = (
        dataset_root / f"videos/chunk-{chunk_idx:03d}/observation.images.front/episode_{episode_idx:06d}.mp4"
    )

    if not parquet_path.exists():
        print(f"  [skip] parquet not found: {parquet_path}")
        return
    if not video_path.exists():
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

    ref_w, ref_h = ref_resolution
    K = scale_intrinsics(intrinsics, ref_w, ref_h, vid_w, vid_h) if (vid_w, vid_h) != (ref_w, ref_h) else intrinsics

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

            left_nonzero = np.any(np.abs(left_pts_3d) > 1e-6, axis=1)
            right_nonzero = np.any(np.abs(right_pts_3d) > 1e-6, axis=1)

            if left_nonzero.any():
                left_2d = project_3d_to_2d(left_pts_3d, K, vid_w, vid_h)
                left_valid = left_nonzero & (left_2d[:, 0] >= 0)
                draw_hand_on_frame(frame, left_2d, COLOR_LEFT_WRIST, left_valid)
                if left_nonzero[0] and np.any(np.abs(action[3:9]) > 1e-6):
                    draw_axes_on_frame(frame, left_pts_3d[0], left_R, K, vid_w, vid_h)

            if right_nonzero.any():
                right_2d = project_3d_to_2d(right_pts_3d, K, vid_w, vid_h)
                right_valid = right_nonzero & (right_2d[:, 0] >= 0)
                draw_hand_on_frame(frame, right_2d, COLOR_RIGHT_WRIST, right_valid)
                if right_nonzero[0] and np.any(np.abs(action[27:33]) > 1e-6):
                    draw_axes_on_frame(frame, right_pts_3d[0], right_R, K, vid_w, vid_h)

        cv2.putText(
            frame,
            f"ep={episode_idx} f={frame_idx}/{frames_to_process} [{embodiment_name}]",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        writer.write(frame)

    cap.release()
    writer.release()
    print(f"  [done] {out_path.name} ({frames_to_process} frames, {vid_w}x{vid_h})")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize EgoVerse 48-D hand actions projected onto video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset_root", type=str, required=True,
        help="Path to the LeRobot dataset root (with data/ and videos/ subdirs).",
    )
    parser.add_argument(
        "--embodiment", type=str, required=True,
        choices=list(EMBODIMENT_CONFIGS.keys()),
        help="Embodiment type (determines intrinsics and coordinate transform).",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory to save output visualization MP4s.",
    )
    parser.add_argument("--num_episodes", type=int, default=5,
                        help="Number of episodes to randomly sample.")
    parser.add_argument("--max_frames", type=int, default=300,
                        help="Max frames per episode to render.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for episode sampling.")
    parser.add_argument(
        "--episode_ids", type=int, nargs="*", default=None,
        help="Specific episode IDs to visualize (overrides random sampling).",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    info_path = dataset_root / "meta" / "info.json"
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
        total_episodes = info["total_episodes"]
    else:
        total_episodes = len(list(dataset_root.glob("data/chunk-*/episode_*.parquet")))
        print(f"WARNING: info.json not found, discovered {total_episodes} episodes from parquet files")

    cfg = EMBODIMENT_CONFIGS[args.embodiment]
    intrinsics = cfg["intrinsics"]
    ref_resolution = cfg["resolution"]

    print(f"Dataset:     {dataset_root}")
    print(f"Embodiment:  {args.embodiment}")
    print(f"Intrinsics:  fx={intrinsics[0,0]:.3f} fy={intrinsics[1,1]:.3f} "
          f"cx={intrinsics[0,2]:.3f} cy={intrinsics[1,2]:.3f}")
    print(f"Ref res:     {ref_resolution[0]}x{ref_resolution[1]}")
    print(f"Episodes:    {total_episodes}")
    print(f"Output dir:  {output_dir}")

    if args.episode_ids is not None:
        episode_ids = args.episode_ids
    else:
        random.seed(args.seed)
        episode_ids = sorted(random.sample(
            range(total_episodes), min(args.num_episodes, total_episodes)))

    print(f"Selected:    {episode_ids}")
    print()

    for ep_id in episode_ids:
        print(f"Processing episode {ep_id}...")
        process_episode(
            dataset_root, ep_id, output_dir, args.max_frames,
            intrinsics, ref_resolution, args.embodiment,
        )

    print(f"\nAll done! Visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
