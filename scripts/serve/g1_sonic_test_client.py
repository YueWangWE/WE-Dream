#!/usr/bin/env python3
"""Open-loop test client for G1 Sonic policy server.

Sends real video frames from a LeRobot dataset to the server and compares
predicted vs ground-truth actions. No robot needed.

Frame schedule:
  - Step 0 (initial): send frame [0]               (1 frame, H W 3)
  - Step 1+: send frames at RELATIVE_OFFSETS        (multi frame, T H W 3)

Usage:
    python scripts/serve/g1_sonic_test_client.py \
        --port 5000 \
        --video-dir data/g1_sonic_lerobot/videos/chunk-000/observation.images.head \
        --video-name episode_000000.mp4 \
        --num-chunks 20 \
        --prompt "pour water"
"""

import argparse
import logging
import os
import time
import uuid

import cv2
import numpy as np
import pyarrow.parquet as pq

import eval_utils.policy_server as policy_server
from eval_utils.policy_client import WebsocketClientPolicy

# Frame schedule constants
RELATIVE_OFFSETS = [3, 6, 9, 12, 15, 18, 21, 24]  # 8 frames
ACTION_HORIZON = 24

# g1_sonic dims
STATE_DIM = 43   # qpos(29) + hand_joints(14)
ACTION_DIM = 78  # hand_joints(14) + token(64)

CAMERA_KEY = "observation/head"


def load_all_frames(video_path: str) -> np.ndarray:
    """Load all frames from video. Returns (N, H, W, 3) uint8 RGB."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames from {video_path}")
    return np.stack(frames, axis=0)


def build_frame_schedule(total_frames: int, num_chunks: int) -> list[list[int]]:
    chunks = []
    current_frame = 0
    for _ in range(num_chunks):
        indices = [max(current_frame + off, 0) for off in RELATIVE_OFFSETS]
        if indices[-1] >= total_frames:
            logging.info(f"Frame {indices[-1]} >= {total_frames}, stopping at {len(chunks)} chunks")
            break
        chunks.append(indices)
        current_frame += ACTION_HORIZON
    return chunks


def _log_action(actions: np.ndarray, dt: float) -> None:
    print(
        f"  Action shape: {actions.shape}, "
        f"range: [{actions.min():.4f}, {actions.max():.4f}], "
        f"time: {dt:.2f}s"
    )


def main():
    parser = argparse.ArgumentParser(description="G1 Sonic open-loop test client")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--num-chunks", type=int, default=20)
    parser.add_argument("--prompt", type=str, default="pour water")
    parser.add_argument("--video-dir", type=str, required=True,
                        help="Directory containing episode MP4s")
    parser.add_argument("--video-name", type=str, required=True,
                        help="Episode video filename (e.g. episode_000000.mp4)")
    parser.add_argument("--use-zero-images", action="store_true",
                        help="Send zero images instead of real video")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    logging.info(f"Connecting to G1 Sonic server at {args.host}:{args.port}...")
    client = WebsocketClientPolicy(host=args.host, port=args.port)

    metadata = client.get_server_metadata()
    logging.info(f"Server metadata: {metadata}")
    server_config = policy_server.PolicyServerConfig(**metadata)
    logging.info(f"Server config: {server_config}")

    session_id = str(uuid.uuid4())
    logging.info(f"Session ID: {session_id}")

    # Load video
    video_path = os.path.join(args.video_dir, args.video_name)
    logging.info(f"Loading video from: {video_path}")
    all_frames = load_all_frames(video_path)
    total_frames = all_frames.shape[0]
    logging.info(f"Total frames: {total_frames}, shape: {all_frames.shape}")

    # Load parquet for states and GT actions
    parquet_dir = args.video_dir.replace("videos", "data").replace("/observation.images.head", "")
    parquet_name = args.video_name.replace(".mp4", ".parquet")
    parquet_path = os.path.join(parquet_dir, parquet_name)

    all_states = None
    all_actions = None
    if os.path.exists(parquet_path):
        logging.info(f"Loading parquet: {parquet_path}")
        table = pq.read_table(parquet_path)
        all_states = np.array(table.column("observation.state").to_pylist(), dtype=np.float32)
        all_actions = np.array(table.column("action").to_pylist(), dtype=np.float32)
        logging.info(f"States: {all_states.shape}, Actions: {all_actions.shape}")
    else:
        logging.warning(f"Parquet not found: {parquet_path}, using zero states")

    # Build schedule
    chunks = build_frame_schedule(total_frames, args.num_chunks)
    logging.info(f"Schedule: {len(chunks)} chunks")

    # --- Initial frame ---
    logging.info("=== Initial: frame [0] ===")
    obs = {
        CAMERA_KEY: all_frames[0],  # (H, W, 3)
        "prompt": args.prompt,
        "session_id": session_id,
    }
    if all_states is not None:
        obs["observation/qpos"] = all_states[0, :29]
        obs["observation/hand_joints"] = all_states[0, 29:43]
    else:
        obs["observation/qpos"] = np.zeros(29, dtype=np.float32)
        obs["observation/hand_joints"] = np.zeros(14, dtype=np.float32)

    t0 = time.time()
    actions = client.infer(obs)
    dt = time.time() - t0
    logging.info(f"Initial inference:")
    _log_action(actions, dt)

    # --- Subsequent chunks ---
    all_pred = [actions]
    all_gt = []

    for i, indices in enumerate(chunks):
        anchor = (i + 1) * ACTION_HORIZON
        logging.info(f"=== Chunk {i + 1}/{len(chunks)}: frames {indices}, anchor={anchor} ===")

        selected = all_frames[indices]  # (T, H, W, 3)
        obs = {
            CAMERA_KEY: selected,
            "prompt": args.prompt,
            "session_id": session_id,
        }

        state_idx = min(anchor, len(all_states) - 1) if all_states is not None else 0
        if all_states is not None:
            obs["observation/qpos"] = all_states[state_idx, :29]
            obs["observation/hand_joints"] = all_states[state_idx, 29:43]
        else:
            obs["observation/qpos"] = np.zeros(29, dtype=np.float32)
            obs["observation/hand_joints"] = np.zeros(14, dtype=np.float32)

        t0 = time.time()
        actions = client.infer(obs)
        dt = time.time() - t0
        _log_action(actions, dt)
        all_pred.append(actions)

        # Collect GT for this chunk
        if all_actions is not None:
            gt_start = anchor
            gt_end = min(anchor + ACTION_HORIZON, len(all_actions))
            if gt_start < len(all_actions):
                all_gt.append(all_actions[gt_start:gt_end])

    # --- Summary ---
    logging.info("Sending reset...")
    client.reset({})

    if all_gt:
        gt_cat = np.concatenate(all_gt, axis=0)
        pred_cat = np.concatenate([p[:ACTION_HORIZON] for p in all_pred[1:]], axis=0)
        min_len = min(len(gt_cat), len(pred_cat))
        mse = np.mean((gt_cat[:min_len] - pred_cat[:min_len]) ** 2)
        logging.info(f"Overall MSE ({min_len} steps): {mse:.6f}")

        # Per-component MSE
        mse_hand = np.mean((gt_cat[:min_len, :14] - pred_cat[:min_len, :14]) ** 2)
        mse_token = np.mean((gt_cat[:min_len, 14:] - pred_cat[:min_len, 14:]) ** 2)
        logging.info(f"  hand_joints MSE: {mse_hand:.6f}")
        logging.info(f"  token MSE:       {mse_token:.6f}")

    logging.info("Done.")


if __name__ == "__main__":
    main()
