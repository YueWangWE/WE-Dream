#!/usr/bin/env python3
"""
Convert G1 HDF5 episodes to LeRobot-like layout expected by DreamZero tools.

Input HDF5 layout (per episode):
  - state_body: (T, 31)
  - state_wuji_hand_left: (T, 20)
  - state_wuji_hand_right: (T, 20)
  - action_body: (T, 35)
  - action_wuji_qpos_target_left: (T, 20)
  - action_wuji_qpos_target_right: (T, 20)
  - head: (T,) object, each item is JPEG bytes

Output layout:
  <output_root>/
    data/chunk-000/episode_000000.parquet
    videos/chunk-000/observation.images.head/episode_000000.mp4
    meta/info.json
    meta/g1_head_single_mapping.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import cv2
import h5py
import numpy as np
import pandas as pd


STATE_KEYS = (
    "state_body",
    "state_wuji_hand_left",
    "state_wuji_hand_right",
)
ACTION_KEYS = (
    "action_body",
    "action_wuji_qpos_target_left",
    "action_wuji_qpos_target_right",
)
HEAD_KEY = "head"

MAPPING_FILE = Path(__file__).with_name("g1_head_single_mapping.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert G1 HDF5 to LeRobot-like dataset")
    parser.add_argument(
        "--input-glob",
        type=str,
        default="data/*_robot_31D.hdf5",
        help="Glob pattern of input HDF5 files",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="data/g1_head_single_lerobot",
        help="Output dataset root directory",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Video FPS")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Episodes per chunk")
    parser.add_argument(
        "--max-episodes-per-file",
        type=int,
        default=None,
        help="For debug: limit episodes per input HDF5 file",
    )
    parser.add_argument(
        "--task-text",
        type=str,
        default=None,
        help="Optional fixed task text for all frames",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output directory if it exists",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train split ratio in [0,1]",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation split ratio in [0,1]",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Test split ratio in [0,1]",
    )
    return parser.parse_args()


def _decode_head_jpeg(item: Any) -> np.ndarray:
    if isinstance(item, (bytes, bytearray)):
        arr = np.frombuffer(item, dtype=np.uint8)
    else:
        arr = np.asarray(item, dtype=np.uint8).reshape(-1)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Failed to decode head JPEG frame")
    return img_bgr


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

    # Floor first, then distribute remainder to larger fractional parts.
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
            "observation.state": {"dtype": "float32", "shape": [71], "names": None},
            "action": {"dtype": "float32", "shape": [75], "names": None},
            "annotation.task": {"dtype": "string", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        },
    }


def main() -> None:
    args = parse_args()
    input_files = sorted(Path(".").glob(args.input_glob))
    if not input_files:
        raise FileNotFoundError(f"No HDF5 files matched: {args.input_glob}")

    output_root = Path(args.output_root)
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} already exists, pass --overwrite to replace it")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "meta").mkdir(parents=True, exist_ok=True)

    global_episode = 0
    global_frame_index_offset = 0
    total_frames = 0
    first_hw: tuple[int, int] | None = None

    for h5_path in input_files:
        task_text = args.task_text or h5_path.stem
        with h5py.File(h5_path, "r") as h5f:
            episode_keys = sorted([k for k in h5f.keys() if k.startswith("episode_")])
            if args.max_episodes_per_file is not None:
                episode_keys = episode_keys[: args.max_episodes_per_file]
            print(f"[{h5_path.name}] converting {len(episode_keys)} episodes")

            for ep_name in episode_keys:
                ep_group = h5f[ep_name]
                missing = [k for k in (*STATE_KEYS, *ACTION_KEYS, HEAD_KEY) if k not in ep_group]
                if missing:
                    raise KeyError(f"{h5_path.name}/{ep_name} missing keys: {missing}")

                state = np.concatenate(
                    [
                        ep_group["state_body"][:],
                        ep_group["state_wuji_hand_left"][:],
                        ep_group["state_wuji_hand_right"][:],
                    ],
                    axis=1,
                ).astype(np.float32)
                action = np.concatenate(
                    [
                        ep_group["action_body"][:],
                        ep_group["action_wuji_qpos_target_left"][:],
                        ep_group["action_wuji_qpos_target_right"][:],
                    ],
                    axis=1,
                ).astype(np.float32)

                t = state.shape[0]
                if action.shape[0] != t or ep_group["head"].shape[0] != t:
                    raise ValueError(
                        f"{h5_path.name}/{ep_name} length mismatch: "
                        f"state={state.shape[0]}, action={action.shape[0]}, head={ep_group['head'].shape[0]}"
                    )

                frames_bgr = [_decode_head_jpeg(ep_group["head"][i]) for i in range(t)]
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

                # Keep state/action as list columns so downstream loader can reconstruct vectors.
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

    mapping_out = output_root / "meta/g1_head_single_mapping.json"
    with open(MAPPING_FILE, "r") as src, open(mapping_out, "w") as dst:
        dst.write(src.read())

    print("Done.")
    print(f"  output: {output_root}")
    print(f"  episodes: {global_episode}")
    print(f"  frames: {total_frames}")
    print(f"  info: {info_path}")
    print(f"  mapping: {mapping_out}")


if __name__ == "__main__":
    main()
