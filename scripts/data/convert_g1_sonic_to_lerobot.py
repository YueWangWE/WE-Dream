#!/usr/bin/env python3
"""
Convert G1 Sonic JSON+JPG episodes to LeRobot-like layout expected by DreamZero tools.

Input layout (per episode):
  demonstration_<timestamp>/episode_<N>/
    data.json         -- Array of frame objects
    color/            -- JPG frames
      frame_000000.jpg
      ...

Each frame in data.json:
  {
    "timestamp": int (nanoseconds),
    "states": {"qpos": float[29], "quat": float[4], "hand_joints": float[14]},
    "actions": {"qpos": float[29], "hand_joints": float[14], "token": float[64]},
    "image": "color/frame_XXXXXX.jpg",
    "token": float[64]
  }

Used fields:
  State  = states.qpos (29) + states.hand_joints (14) = 43 dims
  Action = actions.hand_joints (14) + actions.token (64) = 78 dims
  Video  = color/*.jpg (single head camera)

Output layout:
  <output_root>/
    data/chunk-000/episode_000000.parquet
    videos/chunk-000/observation.images.head/episode_000000.mp4
    meta/info.json
    meta/g1_sonic_mapping.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import cv2
import numpy as np
import pandas as pd


STATE_DIM = 43   # qpos(29) + hand_joints(14)
ACTION_DIM = 78  # hand_joints(14) + token(64)

MAPPING_FILE = Path(__file__).with_name("g1_sonic_mapping.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert G1 Sonic JSON+JPG to LeRobot-like dataset")
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/pour_water",
        help="Root directory containing demonstration_*/episode_*/ subdirs",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="data/g1_sonic_lerobot",
        help="Output dataset root directory",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Video FPS")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Episodes per chunk")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="For debug: limit total episodes converted",
    )
    parser.add_argument(
        "--task-text",
        type=str,
        default=None,
        help="Fixed task text for all frames (defaults to directory name)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output directory if it exists",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio")
    return parser.parse_args()


def _write_video_mp4(frames_bgr: list[np.ndarray], output_path: Path, fps: float) -> tuple[int, int]:
    if not frames_bgr:
        raise ValueError(f"No frames to write: {output_path}")
    height, width = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {output_path}")
    for frame in frames_bgr:
        if frame.shape[:2] != (height, width):
            raise ValueError("Inconsistent frame size inside one episode")
        writer.write(frame)
    writer.release()
    return height, width


def _build_splits(
    total_episodes: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, str]:
    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if np.any(ratios < 0):
        raise ValueError(f"Split ratios must be non-negative, got {ratios.tolist()}")
    ratio_sum = float(np.sum(ratios))
    if ratio_sum <= 0:
        raise ValueError("At least one split ratio must be positive")
    ratios = ratios / ratio_sum

    raw = ratios * total_episodes
    counts = np.floor(raw).astype(int)
    remainder = int(total_episodes - int(np.sum(counts)))
    if remainder > 0:
        frac_order = np.argsort(-(raw - counts))
        for i in range(remainder):
            counts[frac_order[i % 3]] += 1

    names = ["train", "val", "test"]
    splits: dict[str, str] = {}
    start = 0
    for name, cnt in zip(names, counts):
        end = start + int(cnt)
        if cnt > 0:
            splits[name] = f"{start}:{end}"
        start = end
    return splits


def _build_info_json(
    total_episodes: int,
    total_frames: int,
    fps: float,
    image_hw: tuple[int, int],
    chunk_size: int,
    splits: dict[str, str],
) -> dict[str, Any]:
    image_h, image_w = image_hw
    return {
        "codebase_version": "v2.0",
        "robot_type": "unitree_g1",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "fps": fps,
        "splits": splits,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "chunks_size": chunk_size,
        "features": {
            "observation.images.head": {
                "dtype": "video",
                "shape": [image_h, image_w, 3],
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": fps,
                    "video.codec": "mp4v",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            },
            "observation.state": {"dtype": "float32", "shape": [STATE_DIM], "names": None},
            "action": {"dtype": "float32", "shape": [ACTION_DIM], "names": None},
            "annotation.task": {"dtype": "string", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        },
    }


def _discover_episodes(input_dir: Path) -> list[Path]:
    """Find all episode directories sorted by demonstration then episode index.

    Supports two layouts:
      1. input_dir/demonstration_*/episode_*   (nested)
      2. input_dir/episode_*                   (flat)
    """
    episodes = []
    # Try nested layout first
    for demo_dir in sorted(input_dir.glob("demonstration_*")):
        if not demo_dir.is_dir():
            continue
        for ep_dir in sorted(demo_dir.glob("episode_*")):
            if not ep_dir.is_dir():
                continue
            if (ep_dir / "data.json").exists() and (ep_dir / "color").is_dir():
                episodes.append(ep_dir)
    # Fall back to flat layout
    if not episodes:
        for ep_dir in sorted(input_dir.glob("episode_*")):
            if not ep_dir.is_dir():
                continue
            if (ep_dir / "data.json").exists() and (ep_dir / "color").is_dir():
                episodes.append(ep_dir)
    return episodes


def _load_episode(ep_dir: Path) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Load one episode, return (state [T,43], action [T,78], frames_bgr)."""
    with open(ep_dir / "data.json") as f:
        data = json.load(f)

    # Filter out frames missing required fields
    valid_data = [f for f in data if "image" in f]
    if len(valid_data) < len(data):
        print(f"  [WARN] {ep_dir.name}: skipped {len(data) - len(valid_data)} frames missing 'image' field")
    data = valid_data

    t = len(data)
    state = np.zeros((t, STATE_DIM), dtype=np.float32)
    action = np.zeros((t, ACTION_DIM), dtype=np.float32)
    frames_bgr = []

    for i, frame in enumerate(data):
        # State: qpos(29) + hand_joints(14)
        qpos = np.array(frame["states"]["qpos"], dtype=np.float32)
        hand_state = np.array(frame["states"]["hand_joints"], dtype=np.float32)
        state[i] = np.concatenate([qpos, hand_state])

        # Action: hand_joints(14) + token(64)
        hand_action = np.array(frame["actions"]["hand_joints"], dtype=np.float32)
        token = np.array(frame["actions"]["token"], dtype=np.float32)
        action[i] = np.concatenate([hand_action, token])

        # Image
        img_path = ep_dir / frame["image"]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise ValueError(f"Failed to read image: {img_path}")
        frames_bgr.append(img_bgr)

    return state, action, frames_bgr


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    episode_dirs = _discover_episodes(input_dir)
    if not episode_dirs:
        raise FileNotFoundError(f"No episodes found under {input_dir}")
    if args.max_episodes is not None:
        episode_dirs = episode_dirs[: args.max_episodes]

    task_text = args.task_text
    if task_text is None:
        task_text = input_dir.name.replace("_", " ")
        print(f"[INFO] No --task-text provided, using directory name: '{task_text}'")

    output_root = Path(args.output_root)
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} already exists, pass --overwrite to replace it")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "meta").mkdir(parents=True, exist_ok=True)

    print(f"Found {len(episode_dirs)} episodes under {input_dir}")

    global_episode = 0
    global_frame_index_offset = 0
    total_frames = 0
    first_hw: tuple[int, int] | None = None

    for ep_dir in episode_dirs:
        state, action, frames_bgr = _load_episode(ep_dir)
        t = state.shape[0]

        if first_hw is None:
            first_hw = frames_bgr[0].shape[:2]

        chunk_idx = global_episode // args.chunk_size
        parquet_path = output_root / f"data/chunk-{chunk_idx:03d}/episode_{global_episode:06d}.parquet"
        video_path = (
            output_root
            / f"videos/chunk-{chunk_idx:03d}/observation.images.head/episode_{global_episode:06d}.mp4"
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)

        _write_video_mp4(frames_bgr, video_path, args.fps)

        df = pd.DataFrame(
            {
                "observation.state": list(state),
                "action": list(action),
                "annotation.task": [task_text] * t,
                "timestamp": (np.arange(t, dtype=np.float32) / args.fps),
                "episode_index": np.full(t, global_episode, dtype=np.int64),
                "frame_index": np.arange(t, dtype=np.int64),
                "index": np.arange(
                    global_frame_index_offset,
                    global_frame_index_offset + t,
                    dtype=np.int64,
                ),
                "task_index": np.zeros(t, dtype=np.int64),
            }
        )
        df.to_parquet(parquet_path, index=False)

        print(f"  [{global_episode}] {ep_dir.relative_to(input_dir)} -> {t} frames")
        global_episode += 1
        global_frame_index_offset += t
        total_frames += t

    if first_hw is None:
        raise RuntimeError("No frames were converted")

    splits = _build_splits(
        total_episodes=global_episode,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    info = _build_info_json(
        total_episodes=global_episode,
        total_frames=total_frames,
        fps=args.fps,
        image_hw=first_hw,
        chunk_size=args.chunk_size,
        splits=splits,
    )
    info_path = output_root / "meta/info.json"
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    mapping_out = output_root / "meta/g1_sonic_mapping.json"
    with open(MAPPING_FILE, "r") as src, open(mapping_out, "w") as dst:
        dst.write(src.read())

    print("Done.")
    print(f"  output: {output_root}")
    print(f"  episodes: {global_episode}")
    print(f"  frames: {total_frames}")
    print(f"  splits: {splits}")
    print(f"  info: {info_path}")
    print(f"  mapping: {mapping_out}")


if __name__ == "__main__":
    main()
