#!/usr/bin/env python3
"""Convert dual-rate manifest (video chunk + latent_action_chunk) to LeRobot layout.

Output dataset can be consumed by DreamZero pretraining configs after running:
  scripts/data/convert_lerobot_to_gear.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# pylint: disable=no-member


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert dual-rate latent manifest to LeRobot dataset format.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_manifest", required=True, help="Input dual-rate parquet/jsonl.")
    parser.add_argument(
        "--frame_source",
        choices=["mp4", "egoverse_zarr"],
        required=True,
        help="Frame source type for decoding video frames.",
    )
    parser.add_argument(
        "--output_root",
        required=True,
        help="Output LeRobot dataset root path.",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Output trajectory FPS.")
    parser.add_argument(
        "--video_key",
        default="front",
        help="Video key suffix in LeRobot features: observation.images.<video_key>.",
    )
    parser.add_argument(
        "--state_dim",
        type=int,
        default=1,
        help="State dim to emit (zero vector per frame).",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=1000,
        help="Episodes per output chunk directory.",
    )
    parser.add_argument(
        "--task_text_fallback",
        default="pretrain with latent actions",
        help="Fallback task text if manifest has no task/prompt field.",
    )
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=None,
        help="Debug option: convert at most N episodes.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output_root if exists.")
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.98,
        help="Train split ratio.",
    )
    parser.add_argument("--val_ratio", type=float, default=0.01, help="Val split ratio.")
    parser.add_argument("--test_ratio", type=float, default=0.01, help="Test split ratio.")
    return parser.parse_args()


def _load_manifest(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported manifest suffix: {suffix}")


def _parse_list_cell(v: Any) -> list[Any]:
    if isinstance(v, list):
        return v
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, str):
        vv = v.strip()
        if not vv:
            return []
        return json.loads(vv)
    raise TypeError(f"Unsupported list cell type: {type(v)}")


def _read_mp4_frame(path: str, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open mp4: {path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to decode frame {frame_idx} from {path}")
        return frame
    finally:
        cap.release()


def _ndarray_to_bytes(arr: np.ndarray, idx: int) -> bytes:
    if arr.shape == ():
        scalar = arr.item()
        if isinstance(scalar, (bytes, bytearray, memoryview, np.bytes_)):
            return bytes(scalar)
        if isinstance(scalar, np.void):
            return bytes(scalar.tobytes())
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr).reshape(-1).tobytes()
    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(arr.astype(np.uint8, copy=False)).reshape(-1).tobytes()
    if arr.dtype.kind in ("S", "a", "V"):
        return np.ascontiguousarray(arr).reshape(-1).tobytes()
    if arr.dtype == object:
        flat = arr.reshape(-1).tolist()
        chunks: list[bytes] = []
        for x in flat:
            if isinstance(x, (bytes, bytearray, memoryview, np.bytes_)):
                chunks.append(bytes(x))
            elif isinstance(x, np.ndarray):
                chunks.append(_ndarray_to_bytes(x, idx))
            else:
                raise RuntimeError(f"Unexpected object element type at frame {idx}: {type(x)}")
        return b"".join(chunks)
    raise RuntimeError(f"Unexpected ndarray payload at frame {idx}: {arr.dtype}, {arr.shape}")


def _jpeg_item_to_bgr(frame_item: Any, frame_idx: int) -> np.ndarray:
    if isinstance(frame_item, (bytes, bytearray, memoryview, np.bytes_)):
        jpeg_bytes = bytes(frame_item)
    elif isinstance(frame_item, np.ndarray):
        if frame_item.dtype == object and frame_item.shape == ():
            inner = frame_item.item()
            if isinstance(inner, (bytes, bytearray, memoryview, np.bytes_)):
                jpeg_bytes = bytes(inner)
            elif isinstance(inner, np.ndarray):
                jpeg_bytes = _ndarray_to_bytes(inner, frame_idx)
            else:
                raise RuntimeError(f"Unexpected zarr object scalar type at frame {frame_idx}: {type(inner)}")
        else:
            jpeg_bytes = _ndarray_to_bytes(frame_item, frame_idx)
    else:
        raise RuntimeError(f"Unexpected zarr frame type at frame {frame_idx}: {type(frame_item)}")

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Failed to decode jpeg bytes at frame {frame_idx}")
    return frame


class ZarrFrontReader:
    def __init__(self, episode_dir: str) -> None:
        try:
            import zarr  # type: ignore
        except ImportError as exc:
            raise RuntimeError("zarr is required for egoverse_zarr input") from exc
        group = zarr.open_group(episode_dir, mode="r")
        if "images.front_1" not in group:
            raise KeyError(f"{episode_dir} missing images.front_1")
        self.images = group["images.front_1"]

    def read_frame(self, frame_idx: int) -> np.ndarray:
        return _jpeg_item_to_bgr(self.images[int(frame_idx)], frame_idx)


def _write_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float) -> tuple[int, int]:
    if not frames_bgr:
        raise ValueError("No frames to write")
    h, w = frames_bgr[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open writer: {out_path}")
    try:
        for fr in frames_bgr:
            if fr.shape[:2] != (h, w):
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_LINEAR)
            writer.write(fr)
    finally:
        writer.release()
    return h, w


def _expand_video_frames(video_frames: list[np.ndarray], action_horizon: int) -> list[np.ndarray]:
    if not video_frames:
        raise ValueError("video_frames is empty")
    n = len(video_frames)
    out: list[np.ndarray] = []
    for t in range(action_horizon):
        vid_idx = int((t * n) // action_horizon)
        if vid_idx >= n:
            vid_idx = n - 1
        out.append(video_frames[vid_idx])
    return out


def _build_splits(total_episodes: int, train_ratio: float, val_ratio: float, test_ratio: float) -> dict[str, str]:
    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if np.any(ratios < 0):
        raise ValueError(f"Invalid split ratios: {ratios.tolist()}")
    ratios = ratios / max(np.sum(ratios), 1e-12)
    raw = ratios * total_episodes
    counts = np.floor(raw).astype(int)
    rest = int(total_episodes - int(np.sum(counts)))
    if rest > 0:
        order = np.argsort(-(raw - counts))
        for i in range(rest):
            counts[order[i % 3]] += 1
    names = ["train", "val", "test"]
    out: dict[str, str] = {}
    start = 0
    for name, c in zip(names, counts):
        end = start + int(c)
        if c > 0:
            out[name] = f"{start}:{end}"
        start = end
    return out


def _pick_task_text(row: dict[str, Any], fallback: str) -> str:
    for key in ("task", "active_prompt", "annotation.task", "task_text"):
        if key in row and str(row[key]).strip():
            return str(row[key]).strip()
    return fallback


def main() -> None:
    args = parse_args()

    input_path = Path(args.input_manifest)
    if not input_path.exists():
        raise FileNotFoundError(f"input_manifest not found: {input_path}")

    out_root = Path(args.output_root)
    if out_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_root} already exists, pass --overwrite to replace it")
        shutil.rmtree(out_root)
    (out_root / "meta").mkdir(parents=True, exist_ok=True)

    df = _load_manifest(input_path)
    need_cols = {"episode_uid", "src_frame_idx", "latent_action_chunk"}
    miss = need_cols - set(df.columns)
    if miss:
        raise KeyError(f"Manifest missing columns: {sorted(miss)}")
    if "video_src_frame_idxs" not in df.columns:
        raise KeyError("Manifest missing video_src_frame_idxs; rebuild dual-rate manifest with video_horizon.")

    if args.frame_source == "mp4" and "mp4_path" not in df.columns:
        raise KeyError("frame_source=mp4 requires mp4_path column in manifest")
    if args.frame_source == "egoverse_zarr" and "episode_dir" not in df.columns:
        raise KeyError("frame_source=egoverse_zarr requires episode_dir column in manifest")

    if args.max_episodes is not None:
        df = df.head(int(args.max_episodes)).copy()

    total_frames = 0
    global_index = 0
    total_episodes = 0
    image_hw: tuple[int, int] | None = None

    zarr_cache: dict[str, ZarrFrontReader] = {}

    for row in tqdm(df.to_dict(orient="records"), desc="Converting dual manifest episodes"):
        latent_chunk = np.asarray(_parse_list_cell(row["latent_action_chunk"]), dtype=np.float32)
        if latent_chunk.ndim != 2:
            raise ValueError(f"latent_action_chunk must be [H, D], got {latent_chunk.shape}")
        action_horizon, latent_dim = int(latent_chunk.shape[0]), int(latent_chunk.shape[1])
        if action_horizon <= 0 or latent_dim <= 0:
            raise ValueError(f"Invalid latent shape: {latent_chunk.shape}")

        video_src_idxs = [int(x) for x in _parse_list_cell(row["video_src_frame_idxs"])]
        if not video_src_idxs:
            raise ValueError("video_src_frame_idxs is empty")

        raw_frames: list[np.ndarray] = []
        if args.frame_source == "mp4":
            src_path = str(row["mp4_path"])
            for fid in video_src_idxs:
                raw_frames.append(_read_mp4_frame(src_path, fid))
        else:
            episode_dir = str(row["episode_dir"])
            if episode_dir not in zarr_cache:
                zarr_cache[episode_dir] = ZarrFrontReader(episode_dir)
            zr = zarr_cache[episode_dir]
            for fid in video_src_idxs:
                raw_frames.append(zr.read_frame(fid))

        frames_30hz = _expand_video_frames(raw_frames, action_horizon)

        chunk_idx = total_episodes // int(args.chunk_size)
        parquet_path = out_root / f"data/chunk-{chunk_idx:03d}/episode_{total_episodes:06d}.parquet"
        video_path = (
            out_root
            / f"videos/chunk-{chunk_idx:03d}/observation.images.{args.video_key}/episode_{total_episodes:06d}.mp4"
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)

        h, w = _write_mp4(frames_30hz, video_path, float(args.fps))
        if image_hw is None:
            image_hw = (h, w)

        task_text = _pick_task_text(row, args.task_text_fallback)
        state = np.zeros((action_horizon, int(args.state_dim)), dtype=np.float32)

        ep_df = pd.DataFrame(
            {
                "observation.state": list(state),
                "action": [vec.tolist() for vec in latent_chunk],
                "annotation.task": [task_text] * action_horizon,
                "timestamp": (np.arange(action_horizon, dtype=np.float32) / float(args.fps)),
                "episode_index": np.full(action_horizon, total_episodes, dtype=np.int64),
                "frame_index": np.arange(action_horizon, dtype=np.int64),
                "index": np.arange(global_index, global_index + action_horizon, dtype=np.int64),
                "task_index": np.zeros(action_horizon, dtype=np.int64),
                "source_episode_uid": [str(row["episode_uid"])] * action_horizon,
                "source_start_frame_idx": np.full(action_horizon, int(row["src_frame_idx"]), dtype=np.int64),
            }
        )
        ep_df.to_parquet(parquet_path, index=False)

        total_frames += action_horizon
        global_index += action_horizon
        total_episodes += 1

    if image_hw is None:
        raise RuntimeError("No episodes converted")

    splits = _build_splits(total_episodes, args.train_ratio, args.val_ratio, args.test_ratio)
    info = {
        "codebase_version": "v2.0",
        "robot_type": "dream",
        "total_episodes": int(total_episodes),
        "total_frames": int(total_frames),
        "total_tasks": 1,
        "fps": float(args.fps),
        "splits": splits,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "chunks_size": int(args.chunk_size),
        "features": {
            f"observation.images.{args.video_key}": {
                "dtype": "video",
                "shape": [int(image_hw[0]), int(image_hw[1]), 3],
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": float(args.fps),
                    "video.codec": "mp4v",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            },
            "observation.state": {"dtype": "float32", "shape": [int(args.state_dim)], "names": None},
            "action": {"dtype": "float32", "shape": [int(latent_dim)], "names": None},
            "annotation.task": {"dtype": "string", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        },
    }
    with (out_root / "meta/info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print("[convert_dual_rate_manifest_to_lerobot] done")
    print(f"  input_manifest: {input_path}")
    print(f"  episodes: {total_episodes}")
    print(f"  total_frames: {total_frames}")
    print(f"  latent_dim: {latent_dim}")
    print(f"  output_root: {out_root}")
    print(f"  info_json: {out_root / 'meta' / 'info.json'}")


if __name__ == "__main__":
    main()
