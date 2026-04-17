#!/usr/bin/env python3
"""Test client for AR_droid policy server using roboarena interface.

Sends real video frames from debug_image/ directory instead of zero dummy images.

Frame schedule (matching debug_inference.py):
  - Step 0 (initial): send frame [0]             (1 frame, H W 3)
  - Step 1: send frames [0, 7, 15, 23]           (4 frames, 4 H W 3)
  - Step 2: send frames [24, 31, 39, 47]         (4 frames)
  - Step 3: send frames [48, 55, 63, 71]         (4 frames)
  - ...

Expected server configuration:
    - image_resolution: (180, 320)
    - n_external_cameras: 2
    - needs_wrist_camera: True
    - action_space: "joint_position"

Usage:
    # Start server with roboarena interface:
    torchrun --nproc_per_node=8 socket_test_optimized_AR.py --port 8000

    # Run this test:
    python test_client_AR.py --host <server_host> --port 8000

    # Use zero images instead of real video (old behavior):
    python test_client_AR.py --host <server_host> --port 8000 --use-zero-images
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

# VIDEO_DIR = os.path.join(os.path.dirname(__file__), "debug_image")
VIDEO_DIR = ""


# roboarena key -> video filename
CAMERA_FILES = {
    "observation/egocentric": "",
}

# Frame schedule constants (matching debug_inference.py)
# RELATIVE_OFFSETS = [-23, -16, -8, 0]
# RELATIVE_OFFSETS = [3, 6, 9, 12, 15, 18, 21, 24] # 8 frames
RELATIVE_OFFSETS = [1, 8, 16, 24] # 4 frames # from boqian: must be 4 frames or 9 frames, shoudn't be 8 frame! 
                                  # Or the lazy_joint_video_action function won't use "if videos.shape[2] == 4 or videos.shape[2] == 9:" and update the "first frame observation" as the latest condition!
ACTION_HORIZON = 24


def load_all_frames(video_path: str) -> np.ndarray:
    """Load all frames from a video file. Returns (N, H, W, 3) uint8 array (RGB)."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames loaded from {video_path}")
    return np.stack(frames, axis=0)


def load_camera_frames(video_dir: str, video_name: str) -> dict[str, np.ndarray]:
    """Load all video frames for each camera from the debug_image/ directory.

    Returns:
        Dict mapping roboarena camera keys to (N, H, W, 3) uint8 arrays.
    """
    camera_frames: dict[str, np.ndarray] = {}
    for cam_key, _ in CAMERA_FILES.items():
        path = os.path.join(video_dir, video_name)
        camera_frames[cam_key] = load_all_frames(path)
        logging.info(f"Loaded {cam_key}: {camera_frames[cam_key].shape}")
    return camera_frames


def build_frame_schedule(total_frames: int, num_chunks: int) -> list[list[int]]:
    """Build the frame index schedule for multi-frame chunks.

    Returns a list of frame-index lists. Each inner list has 4 indices.
    """
    chunks: list[list[int]] = []
    current_frame = 0  # first anchor frame
    for _ in range(num_chunks):
        indices = [max(current_frame + off, 0) for off in RELATIVE_OFFSETS]
        if indices[-1] >= total_frames:
            logging.info(
                f"Frame {indices[-1]} >= {total_frames}, stopping at {len(chunks)} chunks"
            )
            break
        chunks.append(indices)
        current_frame += ACTION_HORIZON
    return chunks


def _make_obs_from_video(
    camera_frames: dict[str, np.ndarray],
    frame_indices: list[int],
    prompt: str,
    session_id: str,
    state: np.ndarray = None,
    action_only: bool = False,
) -> dict:
    """Build an observation dict from real video frames.

    For 1 frame: each image key is (H, W, 3).
    For 4 frames: each image key is (4, H, W, 3).
    """
    obs: dict = {}
    for cam_key, all_frames in camera_frames.items():
        selected = all_frames[frame_indices]  # (T, H, W, 3)
        if len(frame_indices) == 1:
            selected = selected[0]  # (H, W, 3)
        obs[cam_key] = selected

    if state is None:
        assert False, "state is None. Using zero states."

    obs["observation/left_hand"] = state[0:7].astype(np.float32)
    obs["observation/right_hand"] = state[7:14].astype(np.float32)
    obs["observation/left_arm"] = state[14:21].astype(np.float32)
    obs["observation/right_arm"] = state[21:28].astype(np.float32)
    obs["observation/rpy"] = state[28:31].astype(np.float32)
    obs["observation/height"] = state[31:32].astype(np.float32)
    obs["prompt"] = prompt
    obs["session_id"] = session_id
    if action_only:
        obs["action_only_inference"] = True
        obs["action_attend_to_noisy_video"] = False
    return obs


def _make_zero_observation(
    server_config: policy_server.PolicyServerConfig,
    prompt: str = "pick up the object",
    session_id: str | None = None,
) -> dict:
    """Create a dummy observation matching AR_droid expectations.
    
    AR_droid expects:
        - 2 external cameras (exterior_image_0_left, exterior_image_1_left)
        - 1 wrist camera (wrist_image_left)
        - Image resolution: 180x320 (H x W)
        - joint_position: 7 DoF
        - gripper_position: 1 DoF
    """
    obs = {}
    
    # Determine image resolution
    if server_config.image_resolution is not None:
        h, w = server_config.image_resolution
    else:
        # Default for AR_droid
        h, w = 180, 320
    
    # External cameras (0-indexed in roboarena)
    for i in range(server_config.n_external_cameras):
        obs[f"observation/exterior_image_{i}_left"] = np.zeros((h, w, 3), dtype=np.uint8)
        if server_config.needs_stereo_camera:
            obs[f"observation/exterior_image_{i}_right"] = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Wrist camera
    if server_config.needs_wrist_camera:
        obs["observation/wrist_image_left"] = np.zeros((h, w, 3), dtype=np.uint8)
        if server_config.needs_stereo_camera:
            obs["observation/wrist_image_right"] = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Session ID - should be passed in to ensure consistency within a session
    if server_config.needs_session_id:
        import uuid
        # Generate unique session ID if not provided
        obs["session_id"] = session_id if session_id else str(uuid.uuid4())
    
    # State observations (AR_droid: 7 DoF arm + 1 gripper)
    obs["observation/joint_position"] = np.zeros(7, dtype=np.float32)
    obs["observation/cartesian_position"] = np.zeros(6, dtype=np.float32)
    obs["observation/gripper_position"] = np.zeros(1, dtype=np.float32)
    
    # Language prompt
    obs["prompt"] = prompt
    
    return obs


def test_ar_droid_policy_server(
    host: str = "localhost",
    port: int = 8000,
    num_chunks: int = 15,
    prompt: str = "Move the pan forward and use the brush in the middle of the plates to brush the inside of the pan",
    use_zero_images: bool = False,
    video_dir: str = "",
    video_name: str = "",
    action_only: bool = False,
):
    """Test the AR_droid policy server with roboarena interface.

    When use_zero_images is False (default), loads real video frames from
    debug_image/ and follows the frame schedule from debug_inference.py.
    """
    logging.info(f"Connecting to AR_droid server at {host}:{port}...")
    
    client = WebsocketClientPolicy(host=host, port=port)
    
    # Validate server metadata
    metadata = client.get_server_metadata()
    logging.info(f"Server metadata: {metadata}")
    assert isinstance(metadata, dict), "Metadata should be a dict"
    
    try:
        server_config = policy_server.PolicyServerConfig(**metadata)
    except Exception as e:
        logging.error(f"Error parsing metadata: {e}")
        raise e
    
    # Validate expected AR_droid configuration
    logging.info(f"Server config: {server_config}")
    assert server_config.n_external_cameras == 0, f"Expected 0 external cameras, got {server_config.n_external_cameras}"
    assert server_config.needs_wrist_camera == False, "Expected wrist camera to be disabled"
    assert server_config.action_space == "joint_position", f"Expected joint_position action space, got {server_config.action_space}"
    
    logging.info("Server configuration validated for AR_droid")
    
    # Generate unique session ID for this test run
    import uuid
    session_id = str(uuid.uuid4())
    logging.info(f"Session ID: {session_id}")

    # ── Zero-image fallback mode ──────────────────────────────────────
    if use_zero_images:
        logging.info("Using ZERO dummy images (legacy mode)")
        for i in range(num_chunks):
            obs = _make_zero_observation(server_config, prompt=prompt, session_id=session_id)
            logging.info(f"Inference {i + 1}/{num_chunks}: prompt='{prompt}'")
            t0 = time.time()
            actions = client.infer(obs)
            dt = time.time() - t0
            _log_action(actions, dt)

        logging.info("Sending reset...")
        client.reset({})
        logging.info("Done (zero-image mode).")
        return

    # ── Real video frame mode ─────────────────────────────────────────
    logging.info("Loading real video frames from debug_image/ directory")
    camera_frames = load_camera_frames(video_dir, video_name)

    # Load corresponding parquet file for state and action
    # example video_dir: .../videos/chunk-000/egocentric
    # expected parquet_dir: .../data/chunk-000
    parquet_dir = video_dir.replace("videos", "data").replace("/egocentric", "")
    parquet_name = video_name.replace(".mp4", ".parquet")
    parquet_path = os.path.join(parquet_dir, parquet_name)
    
    all_states = None
    all_actions = None
    if os.path.exists(parquet_path):
        logging.info(f"Loading parquet data from: {parquet_path}")
        table = pq.read_table(parquet_path)
        all_states = np.array(table.column("observation.state").to_pylist(), dtype=np.float32)
        all_actions = np.array(table.column("action").to_pylist(), dtype=np.float32)
        logging.info(f"Loaded all_states shape: {all_states.shape}, all_actions shape: {all_actions.shape}")
    else:
        assert False, f"Parquet file not found at {parquet_path}. Using zero states."

    total_frames = min(v.shape[0] for v in camera_frames.values())
    logging.info(f"Total frames available: {total_frames}")

    # Build frame schedule
    chunks = build_frame_schedule(total_frames, num_chunks)

    logging.info("Frame schedule:")
    logging.info("  Initial: [0]")
    for i, indices in enumerate(chunks):
        logging.info(f"  Chunk {i}: {indices}")

    # Initial: [0]
    # Chunk 0: [3, 6, 9, 12, 15, 18, 21, 24]
    # Chunk 1: [27, 30, 33, 36, 39, 42, 45, 48]
    # Chunk 2: [51, 54, 57, 60, 63, 66, 69, 72]
    # Chunk 3: [75, 78, 81, 84, 87, 90, 93, 96]
    # Chunk 4: [99, 102, 105, 108, 111, 114, 117, 120]
    # Chunk 5: [123, 126, 129, 132, 135, 138, 141, 144]


    if action_only:
        logging.info("Action-only mode enabled: video denoising will be skipped")

    # Step 0: initial single frame
    logging.info("=== Initial: frame [0] ===")
    state_0 = all_states[0] if all_states is not None else None
    obs = _make_obs_from_video(camera_frames, [0], prompt, session_id, state=state_0, action_only=action_only)
    t0 = time.time()
    actions = client.infer(obs)
    dt = time.time() - t0
    _log_action(actions, dt)


    # compute l1 loss between predicted and gt actions
    gt_actions = all_actions[0:ACTION_HORIZON]
    assert actions.shape[0] == ACTION_HORIZON, f"Expected {ACTION_HORIZON} actions, got {actions.shape[0]}"
    l1_loss = float(np.mean(np.abs(actions - gt_actions)))
    logging.info(f"  --> L1 Loss vs GT action: {l1_loss:.6f}")
    
    # for i in range(ACTION_HORIZON):
    #     pred_sample = actions[i]
    #     gt_sample = gt_actions[i]
    #     # np.set_printoptions can make this cleaner
    #     with np.printoptions(precision=4, suppress=True, linewidth=200):
    #         logging.info(f"  [Step {i:02d}]")
    #         logging.info(f"\033[92m    Pred: {pred_sample}\033[0m")
    #         logging.info(f"\033[94m    GT  : {gt_sample}\033[0m")
    #         logging.info(f"\033[91m    Diff: {np.abs(pred_sample - gt_sample)}\033[0m")

    # Subsequent chunks: send 4 frames at a time
    # last_indice = 0
    for chunk_idx, frame_indices in enumerate(chunks):
        logging.info(f"=== Chunk {chunk_idx}: frames {frame_indices} ===")
        current_frame = frame_indices[-1] # anchor frame
        state_curr = all_states[current_frame] if all_states is not None else None
        
        # 每次把上一次inference的最后一帧insert到最前面，这样一共1+8==9帧，有助于vae进行encode
        # frame_indices = [last_indice] + frame_indices
        # last_indice = frame_indices[-1]
        # logging.info(f"==== Inserted frames: {frame_indices}")
        obs = _make_obs_from_video(camera_frames, frame_indices, prompt, session_id, state=state_curr, action_only=action_only)
        t0 = time.time()
        actions = client.infer(obs)
        dt = time.time() - t0
        _log_action(actions, dt)
        
        # GT actions corresponding to the predicted action horizon
        gt_actions = all_actions[current_frame:current_frame + ACTION_HORIZON]
        assert actions.shape[0] == ACTION_HORIZON, f"Expected {ACTION_HORIZON} actions, got {actions.shape[0]}"
        l1_loss = float(np.mean(np.abs(actions - gt_actions)))
        logging.info(f"  --> L1 Loss vs GT action: {l1_loss:.6f}")

        # for i in range(ACTION_HORIZON):
        #     pred_sample = actions[i]
        #     gt_sample = gt_actions[i]
        #     with np.printoptions(precision=4, suppress=True, linewidth=200):
        #         logging.info(f"  [Step {i:02d}]")
        #         logging.info(f"\033[92m    Pred: {pred_sample}\033[0m")
        #         logging.info(f"\033[94m    GT  : {gt_sample}\033[0m")
        #         logging.info(f"\033[91m    Diff: {np.abs(pred_sample - gt_sample)}\033[0m")

    # Reset triggers video save on the server
    logging.info("Sending reset to save video...")
    client.reset({})

    logging.info("Done.")


def _log_action(actions: np.ndarray, dt: float) -> None:
    """Pretty-print action shape, range, and timing."""
    assert isinstance(actions, np.ndarray), f"Expected numpy array, got {type(actions)}"
    assert actions.ndim == 2, f"Expected 2D array, got shape {actions.shape}"
    # assert actions.shape[-1] == 32, (
    #     f"Expected 8 action dims (7 joints + 1 gripper), got {actions.shape[-1]}"
    # )
    logging.info(
        f"  Action shape: {actions.shape}, "
        f"range: [{actions.min():.4f}, {actions.max():.4f}], "
        f"time: {dt:.2f}s"
        # f"actions: {actions}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Test AR_droid policy server with real video frames from debug_image/"
    )
    parser.add_argument("--host", default="localhost", help="Server hostname")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument(
        "--num-chunks",
        type=int,
        default=15,
        help="Number of 4-frame chunks to send after the initial frame (default: 15)",
    )
    parser.add_argument(
        "--prompt",
        default="Pick the bottle and turn right and pour into cup.",
        help="Language prompt for the policy",
    )
    parser.add_argument(
        "--use-zero-images",
        action="store_true",
        help="Use zero dummy images instead of real video frames (legacy mode)",
    )
    parser.add_argument(
        "--video-dir",
        default="/hfm/boqian/liboqian_data/data/real_data/gear/g1/Pick_bottle_and_turn_and_pour_into_cup/videos/chunk-000/egocentric",
        help="Directory containing the video frames",
    )
    parser.add_argument(
        "--video-name",
        default="episode_000001.mp4",
        help="Name of the video file",
    )
    parser.add_argument(
        "--action-only",
        action="store_true",
        help="Enable action-only inference (skip video denoising for faster speed)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    test_ar_droid_policy_server(
        host=args.host,
        port=args.port,
        num_chunks=args.num_chunks,
        prompt=args.prompt,
        use_zero_images=args.use_zero_images,
        video_dir=args.video_dir,
        video_name=args.video_name,
        action_only=args.action_only,
    )


if __name__ == "__main__":
    main()