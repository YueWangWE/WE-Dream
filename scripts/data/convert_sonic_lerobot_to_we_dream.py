#!/usr/bin/env python3
"""
Convert SONIC data-exporter recordings (LeRobot v2.1) to the WE-Dream G1 layout.

Input: one or more dataset roots written by
third_party/GR00T-WholeBodyControl/gear_sonic/scripts/run_data_exporter.py
  <dataset>/meta/{info.json, episodes.jsonl}
  <dataset>/data/chunk-*/episode_*.parquet
  <dataset>/videos/chunk-*/observation.images.ego_view/episode_*.mp4

observation.state / action.wbc are 43-D in robot-model order
(left_leg, right_leg, waist, left_arm, left_hand, right_arm, right_hand, with each
hand ordered index, middle, thumb). They are mapped back to the actuated order
that the G1 clients send at inference time:
  State  = body (29) + left hand (7) + right hand (7) [+ observation.neck_state (2)]
  Action = left hand (7) + right hand (7) [+ action.neck (2)] + action.motion_token (64)
The ZED frame is padded to a macro-block multiple (672x376 -> 672x384), as in
convert_g1_sonic_to_lerobot.py. Episodes listed in discarded_episode_indices are skipped.

Output: the same layout as convert_g1_sonic_to_lerobot.py; continue with
convert_lerobot_to_gear.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
import shutil

import imageio.v3 as iio
import numpy as np
import pandas as pd

from convert_g1_sonic_to_lerobot import (
    ACTION_DIM,
    ACTION_DIM_NECK,
    MAPPING_FILE,
    MAPPING_FILE_NECK,
    STATE_DIM,
    STATE_DIM_NECK,
    _build_info_json,
    _build_splits,
    _pad_to_macro_block,
)

# 43-D robot-model configuration -> actuated body (29, MuJoCo order) and Dex3 hands (7 each).
BODY_IDX = list(range(0, 22)) + list(range(29, 36))
LEFT_HAND_IDX = [26, 27, 28, 22, 23, 24, 25]
RIGHT_HAND_IDX = [40, 41, 42, 36, 37, 38, 39]
VIDEO_KEY = "observation.images.ego_view"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert SONIC LeRobot recordings to the WE-Dream G1 layout")
    parser.add_argument("--input-dir", type=str, nargs="+", required=True,
                        help="One or more dataset roots written by run_data_exporter.py")
    parser.add_argument("--output-root", type=str, default="data/g1_sonic_lerobot",
                        help="Output dataset root directory")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Episodes per output chunk")
    parser.add_argument("--max-episodes", type=int, default=None,
                        help="For debug: limit total episodes converted")
    parser.add_argument("--task-text", type=str, default=None,
                        help="Fixed task text for all frames (defaults to each episode's recorded task)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output directory if it exists")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio")
    parser.add_argument("--include-neck", action="store_true",
                        help="Include observation.neck_state and action.neck (45-D state, 80-D action)")
    parser.add_argument("--shuffle-seed", type=int, default=None,
                        help="Shuffle episodes before assigning IDs; record the order in meta/episode_order.json.")
    return parser.parse_args()


def _validate_output_path(dataset_roots: list[Path], output_root: Path) -> None:
    """Keep both recordings and output separate, including through symlinks."""
    output = output_root.resolve()
    for root in dataset_roots:
        source = root.resolve()
        if output == source or output in source.parents or source in output.parents:
            raise ValueError(f"Output directory {output} overlaps input dataset {source}")


def _read_source_metadata(dataset_roots: list[Path]) -> tuple[float, dict[Path, int]]:
    """Validate every input before any existing output can be removed."""
    fps_by_root: dict[Path, float] = {}
    chunk_sizes: dict[Path, int] = {}
    for root in dataset_roots:
        info_path = root / "meta/info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"Not a LeRobot dataset root: {root}")
        info = json.loads(info_path.read_text())
        try:
            fps = float(info["fps"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{info_path}: fps must be finite and positive") from exc
        if isinstance(info["fps"], bool) or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"{info_path}: fps must be finite and positive, got {info['fps']!r}")
        fps_by_root[root] = fps

        # SONIC's LeRobot exporter uses chunks_size; accept the singular alias
        # from other v2 datasets. Neither depends on the output --chunk-size.
        chunk_size = info.get("chunks_size", info.get("chunk_size", 1000))
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError(f"{info_path}: chunk size must be a positive integer, got {chunk_size!r}")
        chunk_sizes[root] = chunk_size

    fps = fps_by_root[dataset_roots[0]]
    for root, source_fps in fps_by_root.items():
        if source_fps != fps:
            raise ValueError(f"Input FPS mismatch: {root} has {source_fps}, "
                             f"but {dataset_roots[0]} has {fps}; resample inputs before combining them")
    return fps, chunk_sizes


def _discover_episodes(dataset_roots: list[Path]) -> list[tuple[Path, int, str]]:
    """Return (dataset_root, episode_index, task) for every kept episode."""
    episodes = []
    for root in dataset_roots:
        info = json.loads((root / "meta/info.json").read_text())
        discarded = set(info.get("discarded_episode_indices", []))
        for line in (root / "meta/episodes.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep["episode_index"] in discarded:
                continue
            episodes.append((root, ep["episode_index"], ep["tasks"][0]))
    return episodes


def _load_episode(
    root: Path, episode_index: int, chunk_size: int, include_neck: bool
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    chunk = episode_index // chunk_size
    df = pd.read_parquet(root / f"data/chunk-{chunk:03d}/episode_{episode_index:06d}.parquet")
    q = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
    a = np.stack(df["action.wbc"].to_numpy()).astype(np.float32)
    token = np.stack(df["action.motion_token"].to_numpy()).astype(np.float32)

    state_parts = [q[:, BODY_IDX], q[:, LEFT_HAND_IDX], q[:, RIGHT_HAND_IDX]]
    action_parts = [a[:, LEFT_HAND_IDX], a[:, RIGHT_HAND_IDX]]
    if include_neck:
        if "observation.neck_state" not in df.columns or "action.neck" not in df.columns:
            raise KeyError(f"--include-neck requested but {root} episode {episode_index} has no neck fields")
        state_parts.append(np.stack(df["observation.neck_state"].to_numpy()).astype(np.float32))
        action_parts.append(np.stack(df["action.neck"].to_numpy()).astype(np.float32))
    action_parts.append(token)
    state = np.concatenate(state_parts, axis=1)
    action = np.concatenate(action_parts, axis=1)

    video_path = root / f"videos/chunk-{chunk:03d}/{VIDEO_KEY}/episode_{episode_index:06d}.mp4"
    frames_rgb = list(iio.imiter(video_path))
    if len(frames_rgb) != len(df):
        raise ValueError(f"{video_path}: {len(frames_rgb)} video frames vs {len(df)} parquet rows")
    return state, action, frames_rgb


def main() -> None:
    args = parse_args()
    dataset_roots = [Path(p) for p in args.input_dir]
    output_root = Path(args.output_root)
    _validate_output_path(dataset_roots, output_root)
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be a positive integer")
    fps, input_chunk_sizes = _read_source_metadata(dataset_roots)

    episodes = _discover_episodes(dataset_roots)
    if not episodes:
        raise FileNotFoundError(f"No episodes found under {args.input_dir}")
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]
    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(episodes)

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} already exists, pass --overwrite to replace it")
        shutil.rmtree(output_root)
    (output_root / "meta").mkdir(parents=True, exist_ok=True)

    (output_root / "meta/episode_order.json").write_text(json.dumps({
        "shuffle_seed": args.shuffle_seed,
        "episodes": [
            {"episode_index": i, "source": f"{root.name}/episode_{ep:06d}"}
            for i, (root, ep, _) in enumerate(episodes)
        ],
    }, indent=2) + "\n")

    state_dim = STATE_DIM_NECK if args.include_neck else STATE_DIM
    action_dim = ACTION_DIM_NECK if args.include_neck else ACTION_DIM
    print(f"Found {len(episodes)} episodes in {len(dataset_roots)} dataset(s); "
          f"state_dim={state_dim}, action_dim={action_dim}, include_neck={args.include_neck}")

    task_index: dict[str, int] = {}
    global_frame_index_offset = 0
    first_hw: tuple[int, int] | None = None

    for global_episode, (root, src_episode, task) in enumerate(episodes):
        task_text = args.task_text if args.task_text is not None else task
        task_idx = task_index.setdefault(task_text, len(task_index))
        state, action, frames_rgb = _load_episode(root, src_episode, input_chunk_sizes[root], args.include_neck)
        t = state.shape[0]

        chunk_idx = global_episode // args.chunk_size
        parquet_path = output_root / f"data/chunk-{chunk_idx:03d}/episode_{global_episode:06d}.parquet"
        video_path = (
            output_root / f"videos/chunk-{chunk_idx:03d}/observation.images.head/episode_{global_episode:06d}.mp4"
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        video_path.parent.mkdir(parents=True, exist_ok=True)

        frames_padded = [_pad_to_macro_block(f) for f in frames_rgb]
        iio.imwrite(video_path, frames_padded, fps=fps, codec="libx264")
        ep_hw = frames_padded[0].shape[:2]
        if first_hw is None:
            first_hw = ep_hw
        elif ep_hw != first_hw:
            raise ValueError(f"Inconsistent video resolution: {ep_hw} vs {first_hw} ({root} episode {src_episode})")

        pd.DataFrame({
            "observation.state": list(state),
            "action": list(action),
            "annotation.task": [task_text] * t,
            "timestamp": np.arange(t, dtype=np.float32) / fps,
            "episode_index": np.full(t, global_episode, dtype=np.int64),
            "frame_index": np.arange(t, dtype=np.int64),
            "index": np.arange(global_frame_index_offset, global_frame_index_offset + t, dtype=np.int64),
            "task_index": np.full(t, task_idx, dtype=np.int64),
        }).to_parquet(parquet_path, index=False)

        print(f"  [{global_episode}] {root.name}/episode_{src_episode:06d} -> {t} frames ({task_text!r})")
        global_frame_index_offset += t

    total_episodes = len(episodes)
    splits = _build_splits(total_episodes, args.train_ratio, args.val_ratio, args.test_ratio)
    info = _build_info_json(
        total_episodes=total_episodes,
        total_frames=global_frame_index_offset,
        fps=fps,
        image_hw=first_hw,
        chunk_size=args.chunk_size,
        splits=splits,
        state_dim=state_dim,
        action_dim=action_dim,
    )
    info["total_tasks"] = len(task_index)
    (output_root / "meta/info.json").write_text(json.dumps(info, indent=2))
    shutil.copyfile(MAPPING_FILE_NECK if args.include_neck else MAPPING_FILE,
                    output_root / "meta/g1_sonic_mapping.json")

    print("Done.")
    print(f"  output: {output_root}")
    print(f"  episodes: {total_episodes}, frames: {global_frame_index_offset}, tasks: {len(task_index)}")
    print(f"  splits: {splits}")


if __name__ == "__main__":
    main()
