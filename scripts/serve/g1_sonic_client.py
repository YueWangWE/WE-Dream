"""
Real-robot client for G1 Sonic policy server.

Connects to the G1 Sonic inference server, reads camera frames from the robot,
sends observations, and applies predicted actions to the robot.

g1_sonic observation keys sent to server:
    observation/head:        (H, W, 3) or (T, H, W, 3) RGB
    observation/qpos:        (29,) joint positions
    observation/hand_joints: (14,) hand joint positions
    prompt:                  str
    session_id:              str

g1_sonic action received from server: (N, 78)
    [0:14)  -> hand_joints target
    [14:78) -> token (64-dim quantized action)

Usage:
    python scripts/serve/g1_sonic_client.py --host localhost --port 5000 --prompt "pour water"
"""

import os
import time
import threading
import json
from collections import deque

import cv2
import numpy as np
import json_numpy
from multiprocessing import Array, Event

import zmq
import eval_utils.policy_server as policy_server
from eval_utils.policy_client import WebsocketClientPolicy

HOST = None
PORT = None
PROMPT = None

FREQ_VLA = 30
FREQ_CTRL = 60
ACTION_REPEAT = max(1, int(round(FREQ_CTRL / FREQ_VLA)))

MAX_STEPS = 500
IMAGE_BUFFER_SIZE = 100
VIDEO_FREQ = 30
CAMERA_KEY = "observation/head"

RELATIVE_OFFSETS = [-23 - 1, -16 - 1, -8 - 1, 0 - 1]
ACTION_HORIZON = 24

# g1_sonic action layout: hand_joints(14) + token(64) = 78
ACTION_DIM = 78

json_numpy.patch()


class RSCamera:
    def __init__(self):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.connect("tcp://192.168.123.164:5556")

    def get_frame(self):
        self.socket.send(b"get_frame")
        rgb_bytes, _, _ = self.socket.recv_multipart()
        rgb_array = np.frombuffer(rgb_bytes, np.uint8)
        rgb_image = cv2.imdecode(rgb_array, cv2.IMREAD_COLOR)
        return rgb_image


def _log_action(actions: np.ndarray, dt: float) -> None:
    assert isinstance(actions, np.ndarray), f"Expected numpy array, got {type(actions)}"
    assert actions.ndim == 2, f"Expected 2D array, got shape {actions.shape}"
    assert actions.shape[0] == ACTION_HORIZON, f"Expected {ACTION_HORIZON} actions, got {actions.shape[0]}"
    print(
        f"  Action shape: {actions.shape}, "
        f"range: [{actions.min():.4f}, {actions.max():.4f}], "
        f"time: {dt:.2f}s"
    )


def main():
    shared_data = {
        "kill_event": Event(),
        "session_start_event": Event(),
        "failure_event": Event(),
        "end_event": Event(),
        "dirname": None,
    }
    kill_event = shared_data["kill_event"]

    # TODO: Replace with actual G1 Sonic robot interface
    # robot_shm_array = Array("d", 512, lock=False)
    # teleop_shm_array = Array("d", 64, lock=False)
    # master = RobotTaskmaster(...)

    camera = RSCamera()

    pred_action_buffer = {"actions": None, "idx": 0}
    pred_action_lock = threading.Lock()

    image_buffer = deque(maxlen=IMAGE_BUFFER_SIZE)
    image_buffer_lock = threading.Lock()

    state_lock = threading.Lock()
    shared_robot_state = {
        "qpos": None,         # (29,)
        "hand_joints": None,  # (14,)
    }

    running = Event()
    running.set()

    sequence_done_event = Event()
    sequence_done_event.set()

    def make_obs(
        frame_indices: list[int],
        prompt: str,
        session_id: str,
        **kwargs,
    ) -> dict:
        obs: dict = {}
        with image_buffer_lock:
            selected = [image_buffer[i].copy() for i in frame_indices]
        selected = np.stack(selected, axis=0)
        if len(frame_indices) == 1:
            selected = selected[0]
        obs[CAMERA_KEY] = selected

        obs["observation/qpos"] = kwargs["qpos"].astype(np.float32)
        obs["observation/hand_joints"] = kwargs["hand_joints"].astype(np.float32)
        obs["prompt"] = prompt
        obs["session_id"] = session_id
        return obs

    def get_observation():
        frame = camera.get_frame()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with image_buffer_lock:
            image_buffer.append(frame)

    def action_request_thread():
        print(f"Connecting to G1 Sonic server at {HOST}:{PORT}...")
        client = WebsocketClientPolicy(host=HOST, port=PORT)
        metadata = client.get_server_metadata()
        print(f"Server metadata: {metadata}")

        try:
            server_config = policy_server.PolicyServerConfig(**metadata)
        except Exception as e:
            print(f"Error parsing metadata: {e}")
            raise

        print(f"Server config: {server_config}")

        import uuid
        session_id = str(uuid.uuid4())
        print(f"Session ID: {session_id}")

        try:
            # Wait for robot state
            while True:
                with state_lock:
                    qpos = shared_robot_state["qpos"]
                    hand = shared_robot_state["hand_joints"]
                if qpos is None or hand is None:
                    print("[VLA] Waiting for robot state...")
                    time.sleep(1)
                else:
                    break

            for step in range(MAX_STEPS):
                if not running.is_set():
                    break

                sequence_done_event.wait()

                try:
                    with state_lock:
                        qpos = shared_robot_state["qpos"].copy()
                        hand = shared_robot_state["hand_joints"].copy()

                    if step == 0:
                        print("=== Initial: frame [0] ===")
                        frame_indices = [-1]
                        get_observation()
                    else:
                        frame_indices = RELATIVE_OFFSETS
                        with image_buffer_lock:
                            assert len(image_buffer) == ACTION_HORIZON, \
                                f"Expected {ACTION_HORIZON} frames, got {len(image_buffer)}"

                    obs = make_obs(
                        frame_indices=frame_indices,
                        prompt=PROMPT,
                        session_id=session_id,
                        qpos=qpos,
                        hand_joints=hand,
                    )
                    t0 = time.time()
                    actions = client.infer(obs)
                    dt = time.time() - t0
                    _log_action(actions, dt)

                    if len(actions.shape) != 2 or actions.shape[1] != ACTION_DIM:
                        print(f"[VLA] Invalid action shape: {actions.shape}, expected (*, {ACTION_DIM})")
                        assert False

                    image_buffer.clear()
                    with pred_action_lock:
                        pred_action_buffer["actions"] = actions
                        pred_action_buffer["idx"] = 0
                    print(f"[VLA] Got {len(actions)} actions.")
                    sequence_done_event.clear()

                except Exception as e:
                    print(f"[VLA] step {step} failed: {e}")
                    time.sleep(1)

        except KeyboardInterrupt:
            print("\n[VLA] Ctrl+C detected, stopping...")
        finally:
            print("[VLA] Sending reset to server...")
            try:
                client.reset({})
                print("[VLA] Reset sent.")
            except Exception as e:
                print(f"[VLA] Failed to send reset: {e}")
            kill_event.set()

    def apply_action_from_buffer():
        """Read robot state, apply buffered action. Call at FREQ_CTRL Hz."""
        # TODO: Read actual robot state here
        # with state_lock:
        #     shared_robot_state["qpos"] = robot.get_qpos()        # (29,)
        #     shared_robot_state["hand_joints"] = robot.get_hand()  # (14,)

        with pred_action_lock:
            actions = pred_action_buffer["actions"]
            idx = pred_action_buffer["idx"]

            if actions is not None:
                real_idx = idx // ACTION_REPEAT
                if real_idx < len(actions):
                    action = actions[real_idx]
                    pred_action_buffer["idx"] += 1

                    next_real_idx = pred_action_buffer["idx"] // ACTION_REPEAT
                    if next_real_idx == real_idx:
                        get_observation()

                    if next_real_idx >= len(actions):
                        pred_action_buffer["actions"] = None
                        pred_action_buffer["idx"] = 0
                        sequence_done_event.set()

                    # action layout: hand_joints(14) + token(64)
                    hand_joints_cmd = action[0:14]
                    token_cmd = action[14:78]

                    # TODO: Apply hand_joints_cmd and token_cmd to robot
                    # robot.set_hand_joints(hand_joints_cmd)
                    # robot.apply_token(token_cmd)

    # ---- Main loop ----
    vla_thread = threading.Thread(target=action_request_thread, daemon=True)
    vla_thread.start()

    print("[CTRL] Starting control loop...")
    ctrl_dt = 1.0 / FREQ_CTRL
    try:
        while not kill_event.is_set():
            t0 = time.time()
            apply_action_from_buffer()
            elapsed = time.time() - t0
            sleep_time = ctrl_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        print("\n[CTRL] Ctrl+C, shutting down...")
        running.clear()
        kill_event.set()

    vla_thread.join(timeout=5)
    print("[CTRL] Done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="G1 Sonic real-robot client")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--prompt", type=str, default="pour water")
    args = parser.parse_args()

    HOST = args.host
    PORT = args.port
    PROMPT = args.prompt

    main()
