#!/usr/bin/env python3
"""Replay raw G1 SONIC JSON/JPG episodes through the FastWAM websocket server."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openpi_client import msgpack_numpy
from PIL import Image
import websockets.sync.client


ACTION_HORIZON = 24
STATE_QPOS_DIM = 29
STATE_HAND_DIM = 14
ACTION_DIM = 78


@dataclass
class RawEpisode:
    task_name: str
    prompt: str
    episode_dir: Path
    rows: list[dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--dataset-roots-dir", required=True)
    parser.add_argument("--task-mapping-json", required=True)
    parser.add_argument("--task-name", default=None)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--start-anchor", type=int, default=0, help="First frame index for chunked loopback.")
    parser.add_argument("--num-chunks", type=int, default=2)
    parser.add_argument("--prompt", default=None, help="Override mapped task prompt.")
    parser.add_argument("--session-id", default="fastwam-raw-loopback")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output-dir", default=None, help="Optional directory to save pred/gt chunks and summary.")
    return parser.parse_args()


def _load_mapping(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    if not isinstance(mapping, dict):
        raise ValueError(f"Expected mapping JSON object, got {type(mapping)} from {path}")
    return {str(k): str(v) for k, v in mapping.items()}


def _episode_sort_key(path: Path) -> tuple[int, str]:
    suffix = path.name.rsplit("_", 1)[-1]
    if suffix.isdigit():
        return int(suffix), path.name
    return 10**9, path.name


def _load_episode(args: argparse.Namespace) -> RawEpisode:
    dataset_root = Path(args.dataset_roots_dir).expanduser()
    mapping_path = Path(args.task_mapping_json).expanduser()
    mapping = _load_mapping(mapping_path)

    task_names = [args.task_name] if args.task_name else list(mapping)
    for task_name in task_names:
        if task_name not in mapping:
            raise KeyError(f"Task `{task_name}` is not in {mapping_path}")
        task_dir = dataset_root / task_name
        episode_dirs = sorted(
            [p for p in task_dir.glob("episode_*") if (p / "data.json").is_file()],
            key=_episode_sort_key,
        )
        if not episode_dirs:
            continue
        if args.episode_index < 0 or args.episode_index >= len(episode_dirs):
            raise IndexError(
                f"--episode-index {args.episode_index} out of range for {task_dir}; "
                f"found {len(episode_dirs)} episodes"
            )

        episode_dir = episode_dirs[args.episode_index]
        with (episode_dir / "data.json").open("r", encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Expected non-empty list in {episode_dir / 'data.json'}")
        rows = [row for row in rows if isinstance(row, dict) and "image" in row]
        if len(rows) < ACTION_HORIZON:
            raise ValueError(f"{episode_dir} is too short for horizon {ACTION_HORIZON}: {len(rows)} frames")
        return RawEpisode(
            task_name=task_name,
            prompt=str(args.prompt or mapping[task_name]),
            episode_dir=episode_dir,
            rows=rows,
        )

    raise FileNotFoundError(f"No raw episodes found under {dataset_root} for tasks {task_names}")


def _image(row: dict[str, Any], episode_dir: Path) -> np.ndarray:
    image_rel = Path(str(row["image"]))
    image_path = episode_dir / image_rel
    if not image_path.exists():
        image_path = episode_dir / "color" / image_rel.name
    if not image_path.exists():
        raise FileNotFoundError(f"Missing image: {image_path}")
    with Image.open(image_path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _state(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    qpos = np.asarray(row["states"]["qpos"], dtype=np.float32).reshape(-1)
    hand = np.asarray(row["states"]["hand_joints"], dtype=np.float32).reshape(-1)
    if qpos.shape != (STATE_QPOS_DIM,):
        raise ValueError(f"states.qpos shape must be ({STATE_QPOS_DIM},), got {qpos.shape}")
    if hand.shape != (STATE_HAND_DIM,):
        raise ValueError(f"states.hand_joints shape must be ({STATE_HAND_DIM},), got {hand.shape}")
    return qpos, hand


def _action(row: dict[str, Any]) -> np.ndarray:
    hand = np.asarray(row["actions"]["hand_joints"], dtype=np.float32).reshape(-1)
    token = np.asarray(row["actions"]["token"], dtype=np.float32).reshape(-1)
    action = np.concatenate([hand, token], axis=0)
    if action.shape != (ACTION_DIM,):
        raise ValueError(f"action shape must be ({ACTION_DIM},), got {action.shape}")
    return action


def _chunk_ground_truth(rows: list[dict[str, Any]], start: int) -> np.ndarray:
    indices = [min(start + i, len(rows) - 1) for i in range(ACTION_HORIZON)]
    return np.stack([_action(rows[i]) for i in indices], axis=0)


def _metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    diff = pred.astype(np.float64) - gt.astype(np.float64)
    return {
        "l1": float(np.mean(np.abs(diff))),
        "mse": float(np.mean(diff**2)),
        "hand_mse": float(np.mean(diff[:, :STATE_HAND_DIM] ** 2)),
        "token_mse": float(np.mean(diff[:, STATE_HAND_DIM:] ** 2)),
    }


def main() -> None:
    args = parse_args()
    episode = _load_episode(args)
    max_start = max(0, len(episode.rows) - ACTION_HORIZON)
    start_anchor = min(max(0, int(args.start_anchor)), max_start)
    anchors = [min(start_anchor + i * ACTION_HORIZON, max_start) for i in range(max(1, args.num_chunks))]
    anchors = list(dict.fromkeys(anchors))

    packer = msgpack_numpy.Packer()
    uri = f"ws://{args.host}:{args.port}"
    summaries: list[dict[str, Any]] = []
    pred_chunks: list[np.ndarray] = []
    gt_chunks: list[np.ndarray] = []

    with websockets.sync.client.connect(
        uri,
        compression=None,
        max_size=None,
        ping_interval=60,
        ping_timeout=args.timeout,
        close_timeout=10,
    ) as conn:
        metadata = msgpack_numpy.unpackb(conn.recv())
        for chunk_idx, anchor in enumerate(anchors):
            row = episode.rows[anchor]
            qpos, hand_joints = _state(row)
            obs = {
                "endpoint": "infer",
                "observation/head": _image(row, episode.episode_dir),
                "observation/qpos": qpos,
                "observation/hand_joints": hand_joints,
                "prompt": episode.prompt,
                "session_id": args.session_id,
            }
            t0 = time.perf_counter()
            conn.send(packer.pack(obs))
            response = conn.recv()
            elapsed = time.perf_counter() - t0
            if isinstance(response, str):
                raise RuntimeError(f"Server returned error string:\n{response}")
            pred = np.asarray(msgpack_numpy.unpackb(response), dtype=np.float32)
            if pred.shape != (ACTION_HORIZON, ACTION_DIM):
                raise AssertionError(f"Expected action shape {(ACTION_HORIZON, ACTION_DIM)}, got {pred.shape}")
            if not np.isfinite(pred).all():
                raise AssertionError("Predicted action contains non-finite values")
            gt = _chunk_ground_truth(episode.rows, anchor)
            pred_chunks.append(pred)
            gt_chunks.append(gt)
            chunk_summary = {
                "chunk": chunk_idx,
                "anchor": anchor,
                "elapsed_s": elapsed,
                "action_min": float(pred.min()),
                "action_max": float(pred.max()),
                **_metrics(pred, gt),
            }
            summaries.append(chunk_summary)
            print(json.dumps({"chunk": chunk_summary}, sort_keys=True), flush=True)

        conn.send(packer.pack({"endpoint": "reset", "session_id": args.session_id}))
        reset_response = conn.recv()

    aggregate = {
        "ok": True,
        "uri": uri,
        "metadata": metadata,
        "task_name": episode.task_name,
        "prompt": episode.prompt,
        "episode_dir": str(episode.episode_dir),
        "num_chunks": len(summaries),
        "avg_elapsed_s": float(np.mean([s["elapsed_s"] for s in summaries])),
        "avg_l1": float(np.mean([s["l1"] for s in summaries])),
        "avg_mse": float(np.mean([s["mse"] for s in summaries])),
        "avg_hand_mse": float(np.mean([s["hand_mse"] for s in summaries])),
        "avg_token_mse": float(np.mean([s["token_mse"] for s in summaries])),
        "chunks": summaries,
        "reset_response": reset_response,
    }
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "pred_chunks.npy", np.stack(pred_chunks, axis=0))
        np.save(output_dir / "gt_chunks.npy", np.stack(gt_chunks, axis=0))
        aggregate["output_dir"] = str(output_dir)
        (output_dir / "summary.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    print(json.dumps(aggregate, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
