#!/usr/bin/env python3
"""Open-loop test client for G1 Sonic policy server.

Sends real video frames from a LeRobot dataset to the server and compares
predicted vs ground-truth actions. No robot needed.

Frame schedule:
  - Step 0 (initial): send frame [0]               (1 frame, H W 3)
  - Step 1+: send frames at RELATIVE_OFFSETS        (multi frame, T H W 3)

Usage:
    PYTHONPATH=. python scripts/serve/g1_sonic_test_client.py \
        --port 5000 \
        --video-dir data/g1_sonic_lerobot_we-dream-release/videos/chunk-000/observation.images.head \
        --video-name episode_000001.mp4 \
        --num-chunks 24 \
        --prompt "pick up the gray hippo toy and place it into the orange bowl" \
        --action-only --include-neck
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
# RELATIVE_OFFSETS = [3, 6, 9, 12, 15, 18, 21, 24]  # 8 frames
RELATIVE_OFFSETS = [1, 8, 16, 24] # The temporal encoder expects 4 or 9 observed frames, not 8.
                                  # Or the lazy_joint_video_action function won't use "if videos.shape[2] == 4 or videos.shape[2] == 9:" and update the "first frame observation" as the latest condition!
ACTION_HORIZON = 24

# g1_sonic dims
STATE_DIM_DEFAULT = 43      # qpos(29) + hand_joints(14)
ACTION_DIM_DEFAULT = 78     # hand_joints(14) + token(64)
STATE_DIM_NECK = 45         # qpos(29) + hand_joints(14) + neck(2)
ACTION_DIM_NECK = 80        # hand_joints(14) + neck(2) + token(64)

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
    chunks: list[list[int]] = []
    current_frame = 0  # first anchor frame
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
    parser.add_argument("--action-only", action="store_true",
                        help="Enable action-only inference (skip video denoising for faster speed)")
    parser.add_argument("--include-neck", action=argparse.BooleanOptionalAction, default=True,
                        help="Use g1_sonic_neck variant (state 45 / action 80, with neck channel). "
                             "Server must be launched with --include-neck and a matching checkpoint.")
    args = parser.parse_args()

    # Configure logging BEFORE any logging.* call. Calling logging.info() while the
    # root logger has no handlers implicitly runs basicConfig() at WARNING level,
    # which then makes a later basicConfig() a silent no-op and drops every INFO log
    # (the L1/MSE per-chunk + Overall summary). force=True guarantees an INFO handler.
    logging.basicConfig(level=logging.INFO, force=True)

    if args.include_neck:
        state_dim, action_dim = STATE_DIM_NECK, ACTION_DIM_NECK
        hand_slice, neck_slice, token_slice = slice(0, 14), slice(14, 16), slice(16, 80)
    else:
        state_dim, action_dim = STATE_DIM_DEFAULT, ACTION_DIM_DEFAULT
        hand_slice, neck_slice, token_slice = slice(0, 14), None, slice(14, 78)
    logging.info(f"[MODE] include_neck={args.include_neck}, state_dim={state_dim}, action_dim={action_dim}")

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
        assert all_states.shape[1] == state_dim, (
            f"parquet state dim {all_states.shape[1]} != expected {state_dim} "
            f"(toggle --include-neck to match)"
        )
        assert all_actions.shape[1] == action_dim, (
            f"parquet action dim {all_actions.shape[1]} != expected {action_dim} "
            f"(toggle --include-neck to match)"
        )
    else:
        assert False, f"Parquet file not found at {parquet_path}. Using zero states."

    # Build schedule
    chunks = build_frame_schedule(total_frames, args.num_chunks)
    logging.info(f"Schedule: {len(chunks)} chunks")

    logging.info("Frame schedule:")
    logging.info("  Initial: [0]")
    for i, indices in enumerate(chunks):
        logging.info(f"  Chunk {i}: {indices}")

    # Initial: [0]
    # Chunk 0: [1, 8, 16, 24]
    # Chunk 1: [25, 32, 40, 48]
    # Chunk 2: [49, 56, 64, 72]
    # Chunk 3: [73, 80, 88, 96]
    # Chunk 4: [97, 104, 112, 120]
    # Chunk 5: [121, 128, 136, 144]
    # Chunk 6: [145, 152, 160, 168]



    if args.action_only:
        logging.info("Action-only mode enabled: video denoising will be skipped")

    # --- Initial single frame ---
    logging.info("=== Initial: frame [0] ===")
    obs = {
        CAMERA_KEY: all_frames[0],  # (H, W, 3)
        "prompt": args.prompt,
        "session_id": session_id,
    }
    if args.action_only:
        obs["action_only_inference"] = True
        obs["action_attend_to_noisy_video"] = False
    if all_states is not None:
        obs["observation/qpos"] = all_states[0, :29]
        obs["observation/hand_joints"] = all_states[0, 29:43]
        if args.include_neck:
            obs["observation/neck"] = all_states[0, 43:45]
    else:
        assert False, "all_states not fould"
        obs["observation/qpos"] = np.zeros(29, dtype=np.float32)
        obs["observation/hand_joints"] = np.zeros(14, dtype=np.float32)

    t0 = time.time()
    actions = client.infer(obs)
    dt = time.time() - t0
    logging.info(f"Initial inference:")
    _log_action(actions, dt)


    # compute l1 loss between predicted and gt actions
    gt_actions = all_actions[0:ACTION_HORIZON]
    assert actions.shape[0] == ACTION_HORIZON, f"Expected {ACTION_HORIZON} actions, got {actions.shape[0]}"
    l1_loss = float(np.mean(np.abs(actions - gt_actions)))
    logging.info(f"  --> L1 Loss vs GT action: {l1_loss:.6f}")


    # --- Subsequent chunks ---
    all_pred = [actions]
    all_gt = [gt_actions]

    for i, indices in enumerate(chunks):
        anchor = indices[-1]
        logging.info(f"=== Chunk {i}: frames {indices}, anchor={anchor} ===")

        selected = all_frames[indices]  # (T, H, W, 3)
        obs = {
            CAMERA_KEY: selected,
            "prompt": args.prompt,
            "session_id": session_id,
        }
        if args.action_only:
            obs["action_only_inference"] = True
            obs["action_attend_to_noisy_video"] = False

        state_idx = min(anchor, len(all_states) - 1) if all_states is not None else 0
        if all_states is not None:
            obs["observation/qpos"] = all_states[state_idx, :29]
            obs["observation/hand_joints"] = all_states[state_idx, 29:43]
            if args.include_neck:
                obs["observation/neck"] = all_states[state_idx, 43:45]
        else:
            obs["observation/qpos"] = np.zeros(29, dtype=np.float32)
            obs["observation/hand_joints"] = np.zeros(14, dtype=np.float32)

        t0 = time.time()
        actions = client.infer(obs)
        dt = time.time() - t0
        _log_action(actions, dt)
        all_pred.append(actions)

        # Collect GT for this chunk
        gt_start = anchor
        gt_end = min(anchor + ACTION_HORIZON, len(all_actions))
        gt_actions = all_actions[gt_start:gt_end]

        assert actions.shape[0] == ACTION_HORIZON, f"Expected {ACTION_HORIZON} actions, got {actions.shape[0]}"
        # GT may be truncated at end of episode; compare only the overlap.
        valid_len = gt_actions.shape[0]
        actions_trimmed = actions[:valid_len]
        all_pred[-1] = actions_trimmed
        all_gt.append(gt_actions)

        if valid_len == 0:
            logging.info("  --> GT exhausted, skipping L1 computation")
        else:
            l1_loss = float(np.mean(np.abs(actions_trimmed - gt_actions)))
            logging.info(
                f"  --> L1 Loss vs GT action: {l1_loss:.6f} (over {valid_len}/{ACTION_HORIZON} steps)"
            )

    # --- Summary ---
    logging.info("Sending reset...")
    client.reset({})

    if all_gt:
        gt_cat = np.concatenate(all_gt, axis=0)
        pred_cat = np.concatenate(all_pred, axis=0)
        # min_len = min(len(gt_cat), len(pred_cat))
        mse = np.mean((gt_cat - pred_cat) ** 2)
        l1_loss = np.mean(np.abs(gt_cat - pred_cat))
        logging.info(f"Overall MSE : {mse:.6f}")
        logging.info(f"Overall L1 Loss: {l1_loss:.6f}")


        # Per-component MSE
        mse_hand = np.mean((gt_cat[:, hand_slice] - pred_cat[:, hand_slice]) ** 2)
        mse_token = np.mean((gt_cat[:, token_slice] - pred_cat[:, token_slice]) ** 2)
        l1_loss_hand = np.mean(np.abs(gt_cat[:, hand_slice] - pred_cat[:, hand_slice]))
        l1_loss_token = np.mean(np.abs(gt_cat[:, token_slice] - pred_cat[:, token_slice]))
        logging.info(f"  hand_joints MSE: {mse_hand:.6f}")
        if neck_slice is not None:
            mse_neck = np.mean((gt_cat[:, neck_slice] - pred_cat[:, neck_slice]) ** 2)
            l1_loss_neck = np.mean(np.abs(gt_cat[:, neck_slice] - pred_cat[:, neck_slice]))
            logging.info(f"  neck MSE:        {mse_neck:.6f}")
        logging.info(f"  token MSE:       {mse_token:.6f}")
        logging.info(f"  hand_joints L1 Loss: {l1_loss_hand:.6f}")
        if neck_slice is not None:
            logging.info(f"  neck L1 Loss:        {l1_loss_neck:.6f}")
        logging.info(f"  token L1 Loss:       {l1_loss_token:.6f}")

    logging.info("Done.")


if __name__ == "__main__":
    main()
