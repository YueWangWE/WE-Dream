"""
Inference server for G1 Sonic policy (DreamZero).

Wraps GrootSimPolicy in a websocket server using the roboarena interface.
Converts between roboarena observation/action format and DreamZero's g1_sonic format.

Default (no --include-neck):
    Observation keys (from client):
        observation/head:        (H, W, 3) or (T, H, W, 3) RGB image
        observation/qpos:        (29,)
        observation/hand_joints: (14,)
    DreamZero internal keys:
        video.head, state.qpos (1,29), state.hand_joints (1,14), annotation.task
    Action output keys:
        action.hand_joints (N,14) + action.token (N,64) -> (N, 78)

With --include-neck (must match a g1_sonic_neck checkpoint):
    Observation keys also include:
        observation/neck:        (2,)
    DreamZero internal keys also include state.neck (1,2)
    Action output keys:
        action.hand_joints (N,14) + action.neck (N,2) + action.token (N,64) -> (N, 80)

Usage:
    export CUDA_VISIBLE_DEVICES=0,1
    python -m torch.distributed.run --standalone --nproc_per_node=2 \
        scripts/serve/g1_sonic_server.py \
        --port 5000 \
        --enable-dit-cache \
        --model-path ./checkpoints/dreamzero_g1_sonic_pour_water/checkpoint-10000

    # Neck variant
    python -m torch.distributed.run --standalone --nproc_per_node=1 \
        scripts/serve/g1_sonic_server.py \
        --port 5000 \
        --include-neck \
        --model-path ./checkpoints/dreamzero_g1_sonic_throw_trash_wan/checkpoint-10000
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


def _gpu_mem_str() -> str:
    """Real total GPU memory for THIS process/rank (weights + activations + KV cache + all).

    Unlike the DiT-only benchmark, the server holds the whole pipeline (DiT, T5 text
    encoder, VAE, CLIP image encoder), so this reflects the true deployment footprint.
    """
    if not torch.cuda.is_available():
        return "cuda n/a"
    alloc = torch.cuda.memory_allocated() / 1e9
    peak = torch.cuda.max_memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    return f"alloc={alloc:.2f}GB peak={peak:.2f}GB reserved={reserved:.2f}GB"

@dataclasses.dataclass
class Args:
    port: int = 5000
    host: str = "0.0.0.0"
    """Interface to bind the websocket server to. Use "127.0.0.1" for local open-loop
    testing so that internet port scanners on this node's public IP cannot spam the log
    with rejected HTTP handshakes. Keep "0.0.0.0" for real deployment with a remote client."""
    timeout_seconds: int = 50000
    model_path: str = "./checkpoints/dreamzero_g1_sonic_pour_water/checkpoint-10000"
    enable_dit_cache: bool = False
    index: int = 0
    max_chunk_size: int | None = None
    warmup_mode: str = "both"
    include_neck: bool = False
    """Switch to the g1_sonic_neck embodiment (state 45 / action 80, with a 2-dim neck channel).
    The model checkpoint must have been trained with INCLUDE_NECK=1."""
    save_dumps: bool = False
    """Save per-chunk debug artifacts (input frames, VAE-decoded predicted videos, state/action
    npy, side-by-side videos). This runs an extra VAE decode per chunk and writes many files, which
    significantly slows down inference. Off by default to restore the original server speed; pass
    --save-dumps to enable debug logging."""
    fp8: bool = False
    """Quantize the DiT GEMMs (q/k/v/o + cross-attn + ffn) to FP8 via torchao at load time.
    The DiT is quantized block-by-block on the GPU so the full bf16 model (~33GB) never lands
    on the GPU at once -- required to fit a 32GB RTX 5090. Attention + KV cache stay bf16. Uses
    the TE attention backend (ATTENTION_BACKEND=TE), same scheme as the benchmark (TE + fp8).
    Covers BOTH normal and action_only inference (they share the same quantized weights)."""
    fp8_mode: str = "dynamic"
    """Quantization mode (only used with --fp8). fp8 (8-bit): 'dynamic' (fp8 weight + dynamic fp8
    activation, real fp8 GEMM) or 'weight_only' (fp8 weight, bf16 act). int8 (8-bit, same footprint
    as fp8): 'int8_dynamic' (W8A8) or 'int8_weight_only'. int4 (~half of fp8, lets normal fit 32GB):
    'int4_weight_only' (int4 grouped weight + bf16 act; weight-only, no speedup on small GEMMs,
    larger accuracy hit -- check L1)."""
    fp8_text_encoder: bool = False
    """Also fp8-quantize the T5 text encoder (umT5-xxl, ~11GB bf16) weights, weight-only. T5 runs
    once per inference and is not a bottleneck, so this is a pure memory win (~5.5GB) with minimal
    accuracy impact -- needed to also fit the `normal` path on a 32GB RTX 5090. Independent of which
    DiT mode --fp8-mode picks."""
    fp8_token_embedding: bool = False
    """Also int8-quantize the T5 token_embedding table (256384x4096, ~2.1GB bf16, an nn.Embedding
    not covered by the Linear-only fp8 filter). Per-row int8 weight-only, dequant on lookup -> saves
    ~1GB with minimal accuracy impact. Independent of --fp8-text-encoder; verify L1 on the client."""
    fp8_kv_cache: bool = False
    """Store the self-attention KV cache in fp8 (per-head scale) instead of bf16. The cache is
    dequantized to bf16 right before attention, so this is a pure memory win (no speedup) that
    mostly helps the `normal` path (longer cached window). Cross-attention cache stays bf16.
    Independent of the other --fp8 flags; verify L1 on the client."""
    max_gpu_gb: float | None = None
    """Cap this process's GPU memory to N GB via torch.cuda.set_per_process_memory_fraction. Use
    --max-gpu-gb 32 on a bigger card (e.g. 80GB H100) to faithfully simulate a 32GB RTX 5090: if it
    runs without OOM under the cap, it fits a 32GB card. Compatible with cudagraphs (unlike
    expandable_segments). Default None = no cap."""


# ---------- g1_sonic embodiment constants ----------
FRAMES_PER_CHUNK = 4

# Default (no neck): action = hand_joints(14) + token(64) = 78
ACTION_ORDERED_KEYS_DEFAULT = [
    "action.hand_joints",   # (N, 14)
    "action.token",         # (N, 64)
]

# Neck variant: action = hand_joints(14) + neck(2) + token(64) = 80
ACTION_ORDERED_KEYS_NECK = [
    "action.hand_joints",   # (N, 14)
    "action.neck",          # (N, 2)
    "action.token",         # (N, 64)
]


def _resolve_embodiment(include_neck: bool) -> tuple[str, list[str], list[str]]:
    """Returns (embodiment_tag, action_ordered_keys, dump_state_keys)."""
    if include_neck:
        return (
            "g1_sonic_neck",
            ACTION_ORDERED_KEYS_NECK,
            ["state.qpos", "state.hand_joints", "state.neck"],
        )
    return (
        "g1_sonic",
        ACTION_ORDERED_KEYS_DEFAULT,
        ["state.qpos", "state.hand_joints"],
    )


class G1SonicRoboarenaPolicy:
    """Wrapper that converts roboarena obs/action format <-> DreamZero g1_sonic format."""

    def __init__(
        self,
        groot_policy: GrootSimPolicy,
        signal_group: dist.ProcessGroup,
        output_dir: str | None = None,
        include_neck: bool = False,
        save_dumps: bool = False,
    ) -> None:
        self._policy = groot_policy
        self._signal_group = signal_group
        self._output_dir = output_dir
        self._include_neck = include_neck
        self._save_dumps = save_dumps
        _, self._action_ordered_keys, self._dump_state_keys = _resolve_embodiment(include_neck)
        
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

        # Per-chunk dump state
        self._session_dir: str | None = None
        self._chunk_idx: int = 0
        self._input_frames_per_chunk: list[np.ndarray] = []
        self._pred_frames_per_chunk: list[np.ndarray] = []
        self._actions_per_chunk: list[np.ndarray] = []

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

    @staticmethod
    def _extract_rtc_params(obs: dict) -> dict:
        """Pop Real-Time Chunking control params from the client obs. These are not
        model inputs -- they steer the RTC inference path only."""
        return dict(
            rtc=bool(obs.pop("rtc", False)),
            rtc_commit=bool(obs.pop("rtc_commit", True)),
            inference_delay=int(obs.pop("inference_delay", 10)),
            execution_horizon=int(obs.pop("execution_horizon", 12)),
            mask_schedule=str(obs.pop("mask_schedule", "exponential")),
            guidance_weight=float(obs.pop("guidance_weight", 5.0)),
        )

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

        # State: observation/neck -> state.neck  (1, 2), only when --include-neck
        if self._include_neck:
            assert "observation/neck" in obs, (
                "--include-neck is set but client did not send observation/neck"
            )
            neck = obs["observation/neck"]
            if neck.ndim == 1:
                neck = neck.reshape(1, -1)
            else:
                assert neck.ndim == 2, f"neck has shape {neck.shape}, expected 2D (1, d)"
            assert neck.shape[-1] == 2, f"expected neck dim 2, got {neck.shape[-1]}"
            converted["state.neck"] = neck.astype(np.float64)

        # Prompt
        if "prompt" in obs:
            converted["annotation.task"] = obs["prompt"]

        return converted

    # ---- action conversion ----

    def _convert_action(self, action_dict: dict) -> np.ndarray:
        """Convert DreamZero action dict -> (N, action_dim) array for client.
        action_dim = 78 by default, 80 with --include-neck."""
        parts = []
        for key in self._action_ordered_keys:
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

    # ---- per-chunk dump helpers ----

    def _start_session_dir(self, session_id: str | None) -> None:
        if not self._output_dir:
            return
        ts = datetime.datetime.now().strftime("%m_%d_%H_%M_%S")
        short = (str(session_id)[:8] if session_id else "nosession")
        self._session_dir = os.path.join(self._output_dir, f"session_{ts}_{short}")
        os.makedirs(self._session_dir, exist_ok=True)
        self._chunk_idx = 0
        self._input_frames_per_chunk = []
        self._pred_frames_per_chunk = []
        self._actions_per_chunk = []
        logger.info(f"Session log dir: {self._session_dir}")

    def _decode_video_pred(self, video_pred) -> np.ndarray:
        ah = self._policy.trained_model.action_head
        frames = ah.vae.decode(
            video_pred,
            tiled=ah.tiled,
            tile_size=(ah.tile_size_height, ah.tile_size_width),
            tile_stride=(ah.tile_stride_height, ah.tile_stride_width),
        )
        frames = rearrange(frames, "B C T H W -> B T H W C")[0]
        return ((frames.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)

    def _dump_chunk(self, converted_obs: dict, video_pred, action: np.ndarray) -> None:
        if not self._session_dir:
            return
        chunk_dir = os.path.join(self._session_dir, f"chunk_{self._chunk_idx:06d}")
        os.makedirs(chunk_dir, exist_ok=True)

        # Input frames (what the model saw this chunk)
        input_frames = converted_obs.get("video.head")
        if input_frames is not None:
            input_frames = np.asarray(input_frames)
            np.save(os.path.join(chunk_dir, "input_images.npy"), input_frames)
            for t, img in enumerate(input_frames):
                try:
                    imageio.imwrite(os.path.join(chunk_dir, f"input_{t:02d}.png"), img)
                except Exception as e:
                    logger.warning(f"Chunk {self._chunk_idx} input png save failed: {e}")

        # Instruction
        task = converted_obs.get("annotation.task", "")
        with open(os.path.join(chunk_dir, "instruction.txt"), "w") as f:
            f.write(str(task))

        # State
        state_data = {}
        for key in self._dump_state_keys:
            val = converted_obs.get(key)
            if val is not None:
                state_data[key.replace(".", "_")] = np.asarray(val)
        if state_data:
            np.savez(os.path.join(chunk_dir, "state.npz"), **state_data)

        # Action
        action_arr = np.asarray(action)
        np.save(os.path.join(chunk_dir, "action.npy"), action_arr)
        self._actions_per_chunk.append(action_arr)

        # Predicted video (decoded)
        pred_frames = None
        try:
            with torch.no_grad():
                pred_frames = self._decode_video_pred(video_pred)
            imageio.mimsave(
                os.path.join(chunk_dir, "pred_video.mp4"),
                list(pred_frames), fps=5, codec="libx264",
            )
        except Exception as e:
            logger.warning(f"Chunk {self._chunk_idx} pred video save failed: {e}")

        if input_frames is not None:
            self._input_frames_per_chunk.append(input_frames)
        if pred_frames is not None:
            self._pred_frames_per_chunk.append(pred_frames)

        self._chunk_idx += 1

    def _build_side_by_side(self) -> list[np.ndarray] | None:
        import cv2
        n = min(len(self._input_frames_per_chunk), len(self._pred_frames_per_chunk))
        if n == 0:
            return None
        out: list[np.ndarray] = []
        for i in range(n):
            in_f = self._input_frames_per_chunk[i]   # (Ti, Hi, Wi, 3)
            pr_f = self._pred_frames_per_chunk[i]    # (Tp, Hp, Wp, 3)
            Ti, Tp = in_f.shape[0], pr_f.shape[0]
            if Ti < Tp:
                pad = np.repeat(in_f[-1:], Tp - Ti, axis=0)
                in_f = np.concatenate([in_f, pad], axis=0)
            elif Ti > Tp:
                in_f = in_f[:Tp]
            H = pr_f.shape[1]
            resized = []
            for f in in_f:
                new_w = max(1, int(f.shape[1] * H / f.shape[0]))
                resized.append(cv2.resize(f, (new_w, H)))
            in_aligned = np.stack(resized, axis=0)
            for t in range(Tp):
                out.append(np.concatenate([in_aligned[t], pr_f[t]], axis=1))
        return out

    def _save_session_videos(self) -> None:
        if not self._session_dir:
            return
        if self._actions_per_chunk:
            try:
                all_actions = np.concatenate(self._actions_per_chunk, axis=0)
                np.save(
                    os.path.join(self._session_dir, "actions.npy"),
                    all_actions,
                )
            except Exception as e:
                logger.warning(f"Session actions save failed: {e}")
        if self._input_frames_per_chunk:
            try:
                all_in = np.concatenate(self._input_frames_per_chunk, axis=0)
                imageio.mimsave(
                    os.path.join(self._session_dir, "input_video.mp4"),
                    list(all_in), fps=5, codec="libx264",
                )
            except Exception as e:
                logger.warning(f"Session input video save failed: {e}")
        if self._pred_frames_per_chunk:
            try:
                all_pr = np.concatenate(self._pred_frames_per_chunk, axis=0)
                imageio.mimsave(
                    os.path.join(self._session_dir, "pred_video.mp4"),
                    list(all_pr), fps=5, codec="libx264",
                )
            except Exception as e:
                logger.warning(f"Session pred video save failed: {e}")
        try:
            side = self._build_side_by_side()
            if side:
                imageio.mimsave(
                    os.path.join(self._session_dir, "side_by_side.mp4"),
                    list(side), fps=5, codec="libx264",
                )
        except Exception as e:
            logger.warning(f"Session side-by-side video save failed: {e}")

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

        if self._save_dumps and self._session_dir is None:
            self._start_session_dir(session_id)

        self._msg_index += 1
        self._call_count += 1
        
        # Extract inference flags and set on local model (rank 0)
        action_only, action_attend = self._apply_inference_flags(obs)
        # Extract RTC control params (not model inputs).
        rtc_params = self._extract_rtc_params(obs)
        # Opt-in: RTC clients that understand the richer response ask for metadata
        # (e.g. the periodic KV-wrap prediction). When absent we keep returning the
        # bare action ndarray so legacy clients / the open-loop test client are unaffected.
        return_meta = bool(obs.pop("rtc_return_meta", False))
        
        # Convert observation format
        converted_obs = self._convert_observation(obs)
        
        # Embed flags in converted_obs so workers can apply them too
        converted_obs["__action_only_inference"] = action_only
        converted_obs["__action_attend_to_noisy_video"] = action_attend
        converted_obs["__rtc_params"] = rtc_params
        
        # Signal workers to continue (0 = continue)
        signal_tensor = torch.zeros(1, dtype=torch.int32, device='cpu')
        dist.broadcast(signal_tensor, src=0, group=self._signal_group)
        
        # Broadcast obs to workers
        self._broadcast_batch_to_workers(converted_obs)
        
        # Remove flags before creating batch (they are not model inputs)
        converted_obs.pop("__action_only_inference", None)
        converted_obs.pop("__action_attend_to_noisy_video", None)
        converted_obs.pop("__rtc_params", None)
        
        # Create batch for policy
        batch = Batch(obs=converted_obs)
        
        # Distributed forward pass
        dist.barrier()
        with torch.no_grad():
            if rtc_params["rtc"]:
                result_batch, video_pred = self._policy.lazy_joint_forward_rtc(
                    batch,
                    rtc_commit=rtc_params["rtc_commit"],
                    inference_delay=rtc_params["inference_delay"],
                    execution_horizon=rtc_params["execution_horizon"],
                    mask_schedule=rtc_params["mask_schedule"],
                    guidance_weight=rtc_params["guidance_weight"],
                )
            else:
                result_batch, video_pred = self._policy.lazy_joint_forward_causal(batch)
        dist.barrier()
        
        # Store video predictions for potential saving (skip when action-only returns None).
        # Only retain when dumping is enabled, otherwise these GPU tensors accumulate and add a
        # final VAE decode on reset.
        if self._save_dumps and video_pred is not None:
            self.video_across_time.append(video_pred)
        
        # Extract and convert action
        action_chunk_dict = result_batch.act
        
        # Convert Batch to dict
        action_dict = {}
        for k in dir(action_chunk_dict):
            if k.startswith("action."):
                action_dict[k] = getattr(action_chunk_dict, k)
        
        action = self._convert_action(action_dict)

        # Real total GPU memory for this serving step (weights + activations + KV cache).
        # action_only flag tells which inference path was exercised this call.
        logger.info("[mem][rank%d][call %d][%s] %s",
                    dist.get_rank(), self._call_count,
                    "action_only" if action_only else "normal", _gpu_mem_str())

        if self._save_dumps:
            try:
                self._dump_chunk(converted_obs, video_pred, action)
            except Exception as e:
                logger.warning(f"Chunk dump failed: {e}")

        # Update first call flag
        if self._is_first_call:
            self._is_first_call = False

        if not return_meta:
            return action

        # Predict whether the NEXT re-plan will hit the stride-1 KV-window wrap. On a
        # wrap step the server re-encodes the CLIP anchor and rebuilds the KV cache
        # (see _lazy_joint_video_action_rtc_stride1), which is markedly slower -- the
        # source of the periodic latency spikes the client sees. After this call the
        # action head's current_start_frame holds the cf the NEXT call will enter with,
        # and that call wraps iff cf >= local_attn_size - (num_frame_per_block - 1)
        # (line 1854 in wan_flow_matching_action_tf.py). We hand this flag to the client
        # so it can pre-size its frozen prefix d for the spike and keep that (slower)
        # latency out of its fast-path estimator.
        rtc_next_is_wrap = False
        if rtc_params["rtc"]:
            try:
                ah = self._policy.trained_model.action_head
                wrap_threshold = ah.model.local_attn_size - (ah.num_frame_per_block - 1)
                rtc_next_is_wrap = bool(ah.current_start_frame >= wrap_threshold)
            except Exception as e:
                logger.warning(f"rtc_next_is_wrap prediction failed: {e}")
                rtc_next_is_wrap = False

        return {"actions": action, "rtc_next_is_wrap": rtc_next_is_wrap}

    # ---- reset ----

    def _reset_state(self, save_video: bool = True) -> None:
        save_video = save_video and self._save_dumps
        if save_video:
            try:
                self._save_session_videos()
            except Exception as e:
                logger.warning(f"Session video save failed: {e}")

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
        self._session_dir = None
        self._chunk_idx = 0
        self._input_frames_per_chunk = []
        self._pred_frames_per_chunk = []
        self._actions_per_chunk = []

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
                batch, rtc_params = self._receive_batch_from_rank0()
                # Participate in distributed forward pass
                dist.barrier()
                with torch.no_grad():
                    if rtc_params["rtc"]:
                        result_batch, video_pred = self._policy.lazy_joint_forward_rtc(
                            batch,
                            rtc_commit=rtc_params["rtc_commit"],
                            inference_delay=rtc_params["inference_delay"],
                            execution_horizon=rtc_params["execution_horizon"],
                            mask_schedule=rtc_params["mask_schedule"],
                            guidance_weight=rtc_params["guidance_weight"],
                        )
                    else:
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
        rtc_params = obs.pop("__rtc_params", dict(
            rtc=False, rtc_commit=True, inference_delay=10,
            execution_horizon=12, mask_schedule="exponential", guidance_weight=5.0))
        self._policy.trained_model.action_head.action_only_inference = action_only
        self._policy.trained_model.action_head.action_attend_to_noisy_video = action_attend

        return Batch(obs=obs), rtc_params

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

    # Optionally cap this process's GPU memory to simulate a smaller card (e.g.
    # 32GB RTX 5090 on an 80GB H100). If serving runs without OOM under the cap,
    # the deployment genuinely fits that card. Unlike expandable_segments, this is
    # compatible with inductor's cudagraph trees.
    if args.max_gpu_gb is not None and torch.cuda.is_available():
        dev = torch.cuda.current_device()
        # GPU memory is sized in GiB (binary): a "32GB" RTX 5090 = 32 * 1024^3 bytes.
        gib = 1024 ** 3
        total_bytes = torch.cuda.get_device_properties(dev).total_memory
        # set_per_process_memory_fraction only bounds PyTorch's caching allocator; the
        # CUDA context (~1GiB) lives outside that pool but still occupies the real card.
        # To faithfully simulate a `max_gpu_gb` GiB card, measure the context now (before
        # PyTorch allocates weights) and cap the PyTorch pool to (target - context) so that
        # PyTorch pool + context == target.
        torch.cuda.synchronize(dev)
        free_bytes, _ = torch.cuda.mem_get_info(dev)
        ctx_bytes = max(0, total_bytes - free_bytes - torch.cuda.memory_reserved(dev))
        target_bytes = args.max_gpu_gb * gib
        pool_bytes = max(0, target_bytes - ctx_bytes)
        frac = min(1.0, pool_bytes / total_bytes)
        torch.cuda.set_per_process_memory_fraction(frac, dev)
        logger.info(
            "[mem][rank%d] simulating %.1f GiB card: ctx=%.2f GiB + PyTorch pool=%.2f GiB "
            "(fraction=%.3f of %.1f GiB total)",
            rank, args.max_gpu_gb, ctx_bytes / gib, pool_bytes / gib, frac, total_bytes / gib,
        )

    timeout_delta = datetime.timedelta(seconds=args.timeout_seconds)
    signal_group = dist.new_group(backend="gloo", timeout=timeout_delta)
    logger.info(f"Rank {rank} initialized signal_group (gloo)")

    embodiment_tag_str, _, _ = _resolve_embodiment(args.include_neck)
    logger.info(
        "[MODE] include_neck=%s -> embodiment_tag=%s", args.include_neck, embodiment_tag_str
    )
    quantize = args.fp8_mode if args.fp8 else None
    quantize_text_encoder = "weight_only" if args.fp8_text_encoder else None
    if args.fp8:
        logger.info("[quant][rank%d] quantization ENABLED (mode=%s, backend=torchao, TE attention)",
                    rank, args.fp8_mode)
    if quantize_text_encoder:
        logger.info("[quant][rank%d] T5 text encoder quantization ENABLED (mode=%s)",
                    rank, quantize_text_encoder)
    if args.fp8_token_embedding:
        logger.info("[quant][rank%d] T5 token_embedding int8 quantization ENABLED", rank)
    if args.fp8_kv_cache:
        logger.info("[quant][rank%d] self-attention fp8 KV cache ENABLED", rank)
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag(embodiment_tag_str),
        model_path=args.model_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
        device_mesh=device_mesh,
        quantize=quantize,
        quantize_text_encoder=quantize_text_encoder,
        quantize_token_embedding=args.fp8_token_embedding,
        quantize_kv_cache=args.fp8_kv_cache,
    )
    logger.info("[mem][rank%d] after model load%s: %s",
                rank, " + quant" if args.fp8 else "", _gpu_mem_str())

    # Warmup torch.compile on all ranks before accepting connections.
    if hasattr(policy.trained_model, "action_head") and hasattr(policy.trained_model.action_head, "warmup_compile"):
        policy.trained_model.action_head.warmup_compile(warmup_modes=args.warmup_mode)
        # RTC-specific warmup: warmup_compile above never drives lazy_joint_video_action_rtc,
        # so warm the RTC init / commit(+VAE+recache) / non-commit-reuse / wrap variants here
        # to avoid the first-few-steps compilation spikes on the RTC path.
        if hasattr(policy.trained_model.action_head, "warmup_compile_rtc"):
            policy.trained_model.action_head.warmup_compile_rtc()
    dist.barrier()
    # Peak here = weights + compile/warmup activations + KV cache (both modes warmed).
    logger.info("[mem][rank%d] after warmup (real total peak): %s", rank, _gpu_mem_str())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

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
        include_neck=args.include_neck,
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
        logging.info(f"Binding websocket server to {args.host}:{args.port}")
        roboarena_server = RoboarenaServer(
            policy=wrapper,
            server_config=server_config,
            host=args.host,
            port=args.port,
        )
        try:
            roboarena_server.serve_forever()
        except KeyboardInterrupt:
            logging.info("KeyboardInterrupt received, flushing session videos...")
        finally:
            try:
                wrapper._reset_state(save_video=True)
            except Exception as e:
                logging.warning(f"Flush on exit failed: {e}")
    else:
        worker = WorkerWebsocketServer(policy=policy, signal_group=signal_group)
        worker.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    # Silence per-connection handshake tracebacks from internet port scanners hitting the
    # websocket port with plain HTTP / empty TCP connections. These are harmless rejects
    # (InvalidUpgrade / EOFError) and only spam the log; real server errors are unaffected.
    logging.getLogger("websockets.server").setLevel(logging.CRITICAL)
    args = tyro.cli(Args)
    main(args)