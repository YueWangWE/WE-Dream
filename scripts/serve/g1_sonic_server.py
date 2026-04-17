"""
Inference server for G1 Sonic policy (DreamZero).

Wraps GrootSimPolicy in a websocket server using the roboarena interface.
Converts between roboarena observation/action format and DreamZero's g1_sonic format.

g1_sonic observation keys (from client):
    observation/head:        (H, W, 3) or (T, H, W, 3) RGB image
    observation/qpos:        (29,) joint positions
    observation/hand_joints: (14,) hand joint positions
    prompt:                  str
    session_id:              str

g1_sonic DreamZero internal keys:
    video.head:              (T, H, W, 3) multi-frame video
    state.qpos:              (1, 29)
    state.hand_joints:       (1, 14)
    annotation.task:         str

g1_sonic action output keys:
    action.hand_joints:      (N, 14)
    action.token:            (N, 64)

Usage:
    export CUDA_VISIBLE_DEVICES=0,1
    python -m torch.distributed.run --standalone --nproc_per_node=2 \
        scripts/serve/g1_sonic_server.py \
        --port 5000 \
        --enable-dit-cache \
        --model-path ./checkpoints/dreamzero_g1_sonic_pour_water/checkpoint-10000
"""

import dataclasses
import logging
import socket
import asyncio
import os
import http
import time
import traceback
import datetime

import torch
import tyro
from einops import rearrange
import imageio
import numpy as np

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames
from tianshou.data import Batch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from groot.vla.model.n1_5.sim_policy import GrootSimPolicy
from groot.vla.data.schema import EmbodimentTag

from eval_utils.policy_server import WebsocketPolicyServer as RoboarenaServer
from eval_utils.policy_server import PolicyServerConfig

logger = logging.getLogger(__name__)

@dataclasses.dataclass
class Args:
    port: int = 5000
    timeout_seconds: int = 50000
    model_path: str = "./checkpoints/dreamzero_g1_sonic_pour_water/checkpoint-10000"
    enable_dit_cache: bool = False
    index: int = 0
    max_chunk_size: int | None = None
    warmup_mode: str = "both"


# ---------- g1_sonic embodiment constants ----------
EMBODIMENT_TAG = "g1_sonic"
FRAMES_PER_CHUNK = 4

ACTION_ORDERED_KEYS = [
    "action.hand_joints",   # (N, 14)
    "action.token",         # (N, 64)
]


class G1SonicRoboarenaPolicy:
    """Wrapper that converts roboarena obs/action format <-> DreamZero g1_sonic format."""

    def __init__(
        self,
        groot_policy: GrootSimPolicy,
        signal_group: dist.ProcessGroup,
        output_dir: str | None = None,
    ) -> None:
        self._policy = groot_policy
        self._signal_group = signal_group
        self._output_dir = output_dir
        
        # Frame buffers for accumulation (per camera view)
        self._frame_buffers: dict[str, list[np.ndarray]] = {
            "video.head": [],
        }
        self._call_count = 0
        self._is_first_call = True
        # Session tracking - reset state when new session starts
        self._current_session_id: str | None = None
        
        # Video across time for saving (similar to original server)
        self.video_across_time = []
        self._msg_index = 0
        
        # Create output directory if specified
        if self._output_dir:
            os.makedirs(self._output_dir, exist_ok=True)

    # ---- inference flag helpers ----

    def _apply_inference_flags(self, obs: dict) -> tuple[bool, bool]:
        """Extract inference flags from obs and set on local model's action_head.

        Returns (action_only_inference, action_attend_to_noisy_video) so callers
        can adapt their own behaviour (e.g. skip video saving).
        """
        action_only = obs.pop("action_only_inference", False)
        action_attend = obs.pop("action_attend_to_noisy_video", True)
        self._policy.trained_model.action_head.action_only_inference = action_only
        self._policy.trained_model.action_head.action_attend_to_noisy_video = action_attend
        return action_only, action_attend

    # ---- observation conversion ----

    def _convert_observation(self, obs: dict) -> dict:
        converted = {}

        # Image: observation/head -> video.head
        if "observation/head" in obs:
            data = obs["observation/head"]
            if isinstance(data, np.ndarray):
                if data.ndim == 4:
                    # Multiple frames (T, H, W, 3)
                    self._frame_buffers["video.head"].extend(list(data))
                else:
                    # Single frame (H, W, 3)
                    self._frame_buffers["video.head"].append(data)

        # Determine how many frames to use
        if self._is_first_call:
            # First call: use only 1 frame
            num_frames = 1
        else:
            # Subsequent calls: use exactly FRAMES_PER_CHUNK frames
            num_frames = FRAMES_PER_CHUNK

        for droid_key, buffer in self._frame_buffers.items():
            if len(buffer) > 0:
                if len(buffer) >= num_frames:
                    frames_to_use = buffer[-num_frames:]
                else:
                    frames_to_use = buffer.copy()
                    while len(frames_to_use) < num_frames:
                        frames_to_use.insert(0, buffer[0])
                # Stack to (T, H, W, C)
                video = np.stack(frames_to_use, axis=0)
                converted[droid_key] = video

        # State: observation/qpos -> state.qpos  (1, 29)
        if "observation/qpos" in obs:
            qpos = obs["observation/qpos"]
            if qpos.ndim == 1:
                qpos = qpos.reshape(1, -1)
            else:
                assert qpos.ndim == 2, f"qpos has shape {qpos.shape}, expected 2D (1, d)"
            converted["state.qpos"] = qpos.astype(np.float64)
        else:
            assert False, "server receive None qpos"
           

        # State: observation/hand_joints -> state.hand_joints  (1, 14)
        if "observation/hand_joints" in obs:
            hand = obs["observation/hand_joints"]
            if hand.ndim == 1:
                hand = hand.reshape(1, -1)
            else:
                assert hand.ndim == 2, f"hand has shape {hand.shape}, expected 2D (1, d)"
            converted["state.hand_joints"] = hand.astype(np.float64)
        else:
            assert False, "server receive None hand_joints"

        # Prompt
        if "prompt" in obs:
            converted["annotation.task"] = obs["prompt"]

        return converted

    # ---- action conversion ----

    def _convert_action(self, action_dict: dict) -> np.ndarray:
        """Convert DreamZero action dict -> (N, 78) array for client."""
        parts = []
        for key in ACTION_ORDERED_KEYS:
            value = action_dict.get(key)
            assert value is not None, f"Missing action key: {key}"
            if isinstance(value, torch.Tensor):
                value = value.cpu().numpy()
            elif isinstance(value, np.ndarray):
                pass
            else:
                raise ValueError(f"Invalid action type: {type(value)}")
            # Ensure 2D shape (N, D)
            if value.ndim == 0:
                value = value.reshape(1, 1)
            elif value.ndim == 1:
                # (N,) → (N, 1): treat as N-step single-dim action
                value = value.reshape(-1, 1)
            parts.append(value)
        # concatenate all actions from (N, d) to (N, action_dim)
        return np.concatenate(parts, axis=-1).astype(np.float32)

    # ---- distributed helpers ----

    def _broadcast_batch_to_workers(self, obs: dict) -> None:
        """Broadcast batch data from rank 0 to all other ranks."""
        import pickle
        
        # Serialize the obs
        serialized = pickle.dumps(obs)
        data_size = len(serialized)
        
        # Broadcast size first
        size_tensor = torch.tensor([data_size], dtype=torch.int64, device='cuda')
        dist.broadcast(size_tensor, src=0)
        
        # Broadcast data
        data_tensor = torch.frombuffer(serialized, dtype=torch.uint8).cuda()
        dist.broadcast(data_tensor, src=0)

    # ---- main infer ----

    def infer(self, obs: dict) -> np.ndarray:
        # Check for session change - reset state if new session
        session_id = obs.get("session_id", None)
        if session_id is not None and session_id != self._current_session_id:
            if self._current_session_id is not None:
                logger.info(f"Session changed from '{self._current_session_id}' to '{session_id}', resetting state")
                # Reset state for new session
                self._reset_state()
            else:
                logger.info(f"New session started: '{session_id}'")
            self._current_session_id = session_id
        
        self._msg_index += 1
        self._call_count += 1
        
        # Extract inference flags and set on local model (rank 0)
        action_only, action_attend = self._apply_inference_flags(obs)
        
        # Convert observation format
        converted_obs = self._convert_observation(obs)
        
        # Embed flags in converted_obs so workers can apply them too
        converted_obs["__action_only_inference"] = action_only
        converted_obs["__action_attend_to_noisy_video"] = action_attend
        
        # Signal workers to continue (0 = continue)
        signal_tensor = torch.zeros(1, dtype=torch.int32, device='cpu')
        dist.broadcast(signal_tensor, src=0, group=self._signal_group)
        
        # Broadcast obs to workers
        self._broadcast_batch_to_workers(converted_obs)
        
        # Remove flags before creating batch (they are not model inputs)
        converted_obs.pop("__action_only_inference", None)
        converted_obs.pop("__action_attend_to_noisy_video", None)
        
        # Create batch for policy
        batch = Batch(obs=converted_obs)
        
        # Distributed forward pass
        dist.barrier()
        with torch.no_grad():
            result_batch, video_pred = self._policy.lazy_joint_forward_causal(batch)
        dist.barrier()
        
        # Store video predictions for potential saving (skip when action-only returns None)
        if video_pred is not None:
            self.video_across_time.append(video_pred)
        
        # Extract and convert action
        action_chunk_dict = result_batch.act
        
        # Convert Batch to dict
        action_dict = {}
        for k in dir(action_chunk_dict):
            if k.startswith("action."):
                action_dict[k] = getattr(action_chunk_dict, k)
        
        action = self._convert_action(action_dict)
        
        # Update first call flag
        if self._is_first_call:
            self._is_first_call = False
        
        return action

    # ---- reset ----

    def _reset_state(self, save_video: bool = True) -> None:
        if save_video and len(self.video_across_time) > 0 and self._output_dir:
            try:
                video_cat = torch.cat(self.video_across_time, dim=2)
                ah = self._policy.trained_model.action_head
                frames = ah.vae.decode(
                    video_cat,
                    tiled=ah.tiled,
                    tile_size=(ah.tile_size_height, ah.tile_size_width),
                    tile_stride=(ah.tile_stride_height, ah.tile_stride_width),
                )
                frames = rearrange(frames, "B C T H W -> B T H W C")[0]
                frames = ((frames.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
                ts = datetime.datetime.now().strftime("%m_%d_%H_%M_%S")
                n = (len(frames) - 1) // 8
                existing = len([f for f in os.listdir(self._output_dir) if f.endswith(".mp4")])
                path = os.path.join(self._output_dir, f"{existing:06}_{ts}_n{n}.mp4")
                imageio.mimsave(path, list(frames), fps=5, codec="libx264")
                logger.info(f"Saved video to: {path}")
            except Exception as e:
                logger.warning(f"Failed to save video on reset: {e}")
        # Clear frame buffers
        for key in self._frame_buffers:
            self._frame_buffers[key] = []
        self._call_count = 0
        self._is_first_call = True
        self.video_across_time = []

    def reset(self, reset_info: dict) -> None:
        """Reset the policy state for a new episode.
        
        Clears frame buffers and resets call count.
        """
        self._reset_state(save_video=True)


class WorkerWebsocketServer:
    """Minimal server for non-rank-0 processes: just participates in distributed forward."""

    def __init__(self, policy: GrootSimPolicy, signal_group: dist.ProcessGroup):
        self._policy = policy
        self._signal_group = signal_group

    def serve_forever(self):
        asyncio.run(self._worker_loop())

    async def _worker_loop(self):
        """Worker loop for non-rank-0 processes to participate in distributed inference."""
        logger.info(f"Worker loop started for rank {dist.get_rank()}")
        signal_tensor = torch.zeros(1, dtype=torch.int32, device="cpu")
        while True:
            try:
                # Wait for obs broadcast from rank 0
                # Create a dummy obs dict structure - will be filled by broadcast
                # obs = {}

                dist.broadcast(signal_tensor, src=0, group=self._signal_group)

                signal = signal_tensor.item()
                if signal == 1:
                    logger.info(f"Rank {dist.get_rank()} received shutdown signal")
                    break

                # --- ADD THIS ELIF BLOCK ---
                elif signal == 2:
                    logger.info(f"Rank {dist.get_rank()} received idle signal. Waiting for next client.")
                    # Loop back to the top and wait for the next signal
                    continue

                # Receive the batch data via broadcast/gather mechanism
                # This is a simplified version - the actual obs structure needs to be broadcasted
                batch = self._receive_batch_from_rank0()
                # Participate in distributed forward pass
                dist.barrier()
                with torch.no_grad():
                    result_batch, video_pred = self._policy.lazy_joint_forward_causal(batch)
                dist.barrier()

            except Exception as e:
                logger.error(f"Worker loop error on rank {dist.get_rank()}: {e}")
                traceback.print_exc()
                break

    def _receive_batch_from_rank0(self):
        """Receive batch data from rank 0 using torch.distributed primitives."""
        import pickle

        # Receive the size of the pickled data first
        size_tensor = torch.zeros(1, dtype=torch.int64, device='cuda')
        dist.broadcast(size_tensor, src=0)
        data_size = size_tensor.item()

        # Receive the actual data
        data_tensor = torch.zeros(data_size, dtype=torch.uint8, device='cuda')
        dist.broadcast(data_tensor, src=0)

        # Deserialize
        obs = pickle.loads(data_tensor.cpu().numpy().tobytes())

        # Apply inference flags from rank 0 so all ranks behave identically
        action_only = obs.pop("__action_only_inference", False)
        action_attend = obs.pop("__action_attend_to_noisy_video", True)
        self._policy.trained_model.action_head.action_only_inference = action_only
        self._policy.trained_model.action_head.action_attend_to_noisy_video = action_attend

        return Batch(obs=obs)

# ---- Mesh init ----

def init_mesh() -> DeviceMesh:
    # env vars set by torchrun
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    print(f"Rank {rank}/{world_size} (PID: {os.getpid()}) setting device to {rank}")

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    mesh = init_device_mesh(
        device_type="cuda",
        mesh_shape=(world_size, ),
        mesh_dim_names=("ip", ),
    )
    print(f"Rank {rank}/{world_size} (PID: {os.getpid()}) using device {device}")
    return mesh


def _health_check(connection, request):
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


# ---- Main ----

def main(args: Args) -> None:
    # Set environment variable for DIT cache.
    os.environ["ENABLE_DIT_CACHE"] = "true" if args.enable_dit_cache else "false"

    # Use TE cuDNN backend for attention.
    os.environ["ATTENTION_BACKEND"] = "TE"

    # Increase the recompile limit to 100 for inference due
    # to autoregressive nature of the model (several possible shapes).
    torch._dynamo.config.recompile_limit = 800

    device_mesh = init_mesh()
    rank = dist.get_rank()

    timeout_delta = datetime.timedelta(seconds=args.timeout_seconds)
    signal_group = dist.new_group(backend="gloo", timeout=timeout_delta)
    logger.info(f"Rank {rank} initialized signal_group (gloo)")

    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag(EMBODIMENT_TAG),
        model_path=args.model_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
        device_mesh=device_mesh,
    )

    # Warmup torch.compile on all ranks before accepting connections.
    if hasattr(policy.trained_model, "action_head") and hasattr(policy.trained_model.action_head, "warmup_compile"):
        policy.trained_model.action_head.warmup_compile(warmup_modes=args.warmup_mode)
    dist.barrier()

    # Create server for all ranks - rank 0 handles websocket, others run worker loop
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)

    if rank == 0:
        logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)
        # Create output directory for videos
        # Extract parent directory and checkpoint name from model_path
        parent_dir = os.path.dirname(args.model_path)
        date_suffix = datetime.datetime.now().strftime("%Y%m%d")
        ckpt_name = os.path.basename(args.model_path)
        output_dir = os.path.join(parent_dir, f"real_world_eval_gen_{date_suffix}_{args.index}", ckpt_name)
        os.makedirs(output_dir, exist_ok=True)
        logging.info("Videos will be saved to: %s", output_dir)
    else:
        output_dir = None

    wrapper = G1SonicRoboarenaPolicy(
        groot_policy=policy,
        signal_group=signal_group,
        output_dir=output_dir,
    )

    server_config = PolicyServerConfig(
        image_resolution=(180, 320),  # AR_droid expects 180x320 images
        needs_wrist_camera=False,
        n_external_cameras=0,
        needs_stereo_camera=False,
        needs_session_id=True,  # Track session to reset state for new clients
        action_space="joint_position",
    )

    if rank == 0:
        logging.info(f"Starting G1 Sonic server on port {args.port}")
        logging.info(f"Server config: {server_config}")
        roboarena_server = RoboarenaServer(
            policy=wrapper,
            server_config=server_config,
            host="0.0.0.0",
            port=args.port,
        )
        roboarena_server.serve_forever()
    else:
        worker = WorkerWebsocketServer(policy=policy, signal_group=signal_group)
        worker.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    args = tyro.cli(Args)
    main(args)