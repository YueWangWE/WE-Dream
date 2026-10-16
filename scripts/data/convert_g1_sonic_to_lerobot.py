#!/usr/bin/env python3
"""
Convert G1 Sonic JSON+JPG episodes to LeRobot-like layout expected by WEDream tools.

Input layout (per episode):
  demonstration_<timestamp>/episode_<N>/
    data.json         -- Array of frame objects
    color/            -- JPG frames
      frame_000000.jpg
      ...

Each frame in data.json:
  {
    "timestamp": int (nanoseconds),
    "states": {"qpos": float[29], "quat": float[4], "hand_joints": float[14], "neck": float[2]?},
    "actions": {"qpos": float[29], "hand_joints": float[14], "neck": float[2]?, "token": float[64]},
    "image": "color/frame_XXXXXX.jpg",
    "token": float[64]
  }

Used fields:
  Default (no --include-neck):
    State  = states.qpos (29) + states.hand_joints (14) = 43 dims
    Action = actions.hand_joints (14) + actions.token (64) = 78 dims
  With --include-neck (datasets that contain the neck field):
    State  = states.qpos (29) + states.hand_joints (14) + states.neck (2) = 45 dims
    Action = actions.hand_joints (14) + actions.neck (2) + actions.token (64) = 80 dims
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
import random
from pathlib import Path
import shutil
from typing import Any

import cv2
import imageio.v3 as iio
import numpy as np
import pandas as pd


STATE_DIM = 43   # qpos(29) + hand_joints(14)
ACTION_DIM = 78  # hand_joints(14) + token(64)
STATE_DIM_NECK = 45   # qpos(29) + hand_joints(14) + neck(2)
ACTION_DIM_NECK = 80  # hand_joints(14) + neck(2) + token(64)
NECK_DIM = 2

MAPPING_FILE = Path(__file__).with_name("g1_sonic_mapping.json")
MAPPING_FILE_NECK = Path(__file__).with_name("g1_sonic_mapping_neck.json")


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
    parser.add_argument(
        "--include-neck",
        action="store_true",
        help="Include states.neck (2) and actions.neck (2). State becomes 45 dims, action 80 dims. "
             "Use this for datasets that contain the neck field (e.g. data/throw_trash).",
    )
    parser.add_argument("--shuffle-seed", type=int, default=None,
                        help="Shuffle episodes before assigning IDs; record the order in meta/episode_order.json.")
    return parser.parse_args()


def _pad_to_macro_block(frame: np.ndarray, macro_block_size: int = 16) -> np.ndarray:
    """Pad an HxWxC frame on bottom/right with zeros so H and W are multiples of macro_block_size.

    We pad rather than resize so the image content is preserved exactly. imageio's ffmpeg writer
    would otherwise resize silently (e.g. 376 -> 384), causing a mismatch between the height
    recorded in info.json and the actual height decoded from the mp4 at training time.
    """
    h, w = frame.shape[:2]
    pad_h = (-h) % macro_block_size
    pad_w = (-w) % macro_block_size
    if pad_h == 0 and pad_w == 0:
        return frame
    return cv2.copyMakeBorder(
        frame, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )


def _write_video_mp4(frames_bgr: list[np.ndarray], output_path: Path, fps: float) -> tuple[int, int]:
    if not frames_bgr:
        raise ValueError(f"No frames to write: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Pad to macro-block-aligned size BEFORE writing, so imageio doesn't silently resize.
    frames_padded = [_pad_to_macro_block(f) for f in frames_bgr]
    height, width = frames_padded[0].shape[:2]
    # Convert BGR -> RGB for imageio
    frames_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_padded]
    iio.imwrite(output_path, frames_rgb, fps=fps, codec="libx264")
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
    state_dim: int,
    action_dim: int,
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
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            },
            "observation.state": {"dtype": "float32", "shape": [state_dim], "names": None},
            "action": {"dtype": "float32", "shape": [action_dim], "names": None},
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


def _load_episode(
    ep_dir: Path,
    include_neck: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Load one episode, return (state, action, frames_bgr).

    Without ``include_neck``: state is 43 dims (qpos+hand_joints),
    action is 78 dims (hand_joints+token).
    With ``include_neck``: state is 45 dims (qpos+hand_joints+neck),
    action is 80 dims (hand_joints+neck+token).
    """
    with open(ep_dir / "data.json") as f:
        data = json.load(f)

    # Filter out frames missing required fields
    valid_data = [f for f in data if "image" in f]
    if len(valid_data) < len(data):
        print(f"  [WARN] {ep_dir.name}: skipped {len(data) - len(valid_data)} frames missing 'image' field")
    data = valid_data

    state_dim = STATE_DIM_NECK if include_neck else STATE_DIM
    action_dim = ACTION_DIM_NECK if include_neck else ACTION_DIM

    t = len(data)
    state = np.zeros((t, state_dim), dtype=np.float32)
    action = np.zeros((t, action_dim), dtype=np.float32)
    frames_bgr = []

    for i, frame in enumerate(data):
        qpos = np.array(frame["states"]["qpos"], dtype=np.float32)
        hand_state = np.array(frame["states"]["hand_joints"], dtype=np.float32)
        hand_action = np.array(frame["actions"]["hand_joints"], dtype=np.float32)
        token = np.array(frame["actions"]["token"], dtype=np.float32)

        if include_neck:
            if "neck" not in frame["states"] or "neck" not in frame["actions"]:
                raise KeyError(
                    f"--include-neck requested but frame {i} of {ep_dir} is missing "
                    f"states.neck or actions.neck"
                )
            neck_state = np.array(frame["states"]["neck"], dtype=np.float32)
            neck_action = np.array(frame["actions"]["neck"], dtype=np.float32)
            if neck_state.shape[0] != NECK_DIM or neck_action.shape[0] != NECK_DIM:
                raise ValueError(
                    f"Expected neck dim {NECK_DIM}, got states.neck={neck_state.shape[0]}, "
                    f"actions.neck={neck_action.shape[0]} in {ep_dir}"
                )
            state[i] = np.concatenate([qpos, hand_state, neck_state])
            action[i] = np.concatenate([hand_action, neck_action, token])
        else:
            state[i] = np.concatenate([qpos, hand_state])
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

    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(episode_dirs)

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

    (output_root / "meta/episode_order.json").write_text(json.dumps({
        "shuffle_seed": args.shuffle_seed,
        "episodes": [
            {"episode_index": i, "source": str(ep.relative_to(input_dir))}
            for i, ep in enumerate(episode_dirs)
        ],
    }, indent=2) + "\n")

    state_dim = STATE_DIM_NECK if args.include_neck else STATE_DIM
    action_dim = ACTION_DIM_NECK if args.include_neck else ACTION_DIM
    print(
        f"Found {len(episode_dirs)} episodes under {input_dir}; "
        f"state_dim={state_dim}, action_dim={action_dim}, include_neck={args.include_neck}"
    )

    global_episode = 0
    global_frame_index_offset = 0
    total_frames = 0
    first_hw: tuple[int, int] | None = None

    for ep_dir in episode_dirs:
        state, action, frames_bgr = _load_episode(ep_dir, include_neck=args.include_neck)
        t = state.shape[0]

        chunk_idx = global_episode // args.chunk_size
        parquet_path = output_root / f"data/chunk-{chunk_idx:03d}/episode_{global_episode:06d}.parquet"
        video_path = (
            output_root
            / f"videos/chunk-{chunk_idx:03d}/observation.images.head/episode_{global_episode:06d}.mp4"
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)

        ep_hw = _write_video_mp4(frames_bgr, video_path, args.fps)
        if first_hw is None:
            first_hw = ep_hw
        elif ep_hw != first_hw:
            raise ValueError(
                f"Inconsistent video resolution across episodes: {ep_hw} vs {first_hw} "
                f"(at {ep_dir})"
            )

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
        state_dim=state_dim,
        action_dim=action_dim,
    )
    info_path = output_root / "meta/info.json"
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    mapping_src = MAPPING_FILE_NECK if args.include_neck else MAPPING_FILE
    mapping_out = output_root / "meta/g1_sonic_mapping.json"
    with open(mapping_src, "r") as src, open(mapping_out, "w") as dst:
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
