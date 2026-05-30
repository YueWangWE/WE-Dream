"""
Apply RLinf-derived runtime patches for DreamZero training acceleration.

Call apply_training_patches() once at training startup, before model
instantiation.  The patches are idempotent — calling multiple times is safe.

Derived from:
  external/RLinf/rlinf/models/embodiment/dreamzero/__init__.py
  external/RLinf/rlinf/models/embodiment/dreamzero/patch/
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_PATCHES_APPLIED = False


def _patch_vae_batch_encode() -> None:
    """Replace per-sample VAE encode loop with batch-capable version.

    Original WanVideoVAE.encode() iterates over the batch dimension and
    processes one video at a time.  The patched version passes the full
    (B, C, T, H, W) tensor through in a single call, which is significantly
    faster when micro_batch_size > 1.

    The underlying VideoVAE_.encode() already supports arbitrary batch dims,
    so the only change needed is in the outer WanVideoVAE.encode() method.
    """
    from groot.vla.model.dreamzero.modules import wan_video_vae as vae_module

    def _batched_encode(self, videos, tiled=False, tile_size=(34, 34), tile_stride=(18, 16)):
        if videos.dim() == 4:
            videos = videos.unsqueeze(0)
        if tiled:
            return self.tiled_encode(videos, tile_size, tile_stride)
        return self.single_encode(videos)

    vae_module.WanVideoVAE.encode = _batched_encode

    if hasattr(vae_module, "WanVideoVAE38"):
        vae_module.WanVideoVAE38.encode = _batched_encode

    logger.info("[patch] VAE batch encode enabled")


def _patch_tiled_encode_batch_support() -> None:
    """Upgrade tiled_encode to handle batch dim (B > 1).

    The original tiled_encode allocates weight/values with batch=1 hardcoded.
    This patch uses the actual batch size from the input tensor.
    """
    from groot.vla.model.dreamzero.modules import wan_video_vae as vae_module
    from tqdm import tqdm

    def _batched_tiled_encode(self, video, tile_size, tile_stride):
        B, _, T, H, W = video.shape
        size_h = tile_size[0] * self.upsampling_factor
        size_w = tile_size[1] * self.upsampling_factor
        stride_h = tile_stride[0] * self.upsampling_factor
        stride_w = tile_stride[1] * self.upsampling_factor

        tasks = vae_module.WanVideoVAE._tile_starts_1d_tasks(
            H, W, size_h, size_w, stride_h, stride_w
        ) if hasattr(vae_module.WanVideoVAE, '_tile_starts_1d_tasks') else _build_tile_tasks(
            H, W, size_h, size_w, stride_h, stride_w
        )

        out_T = (T + 3) // 4
        latent_H = H // self.upsampling_factor
        latent_W = W // self.upsampling_factor
        weight = torch.zeros(
            (B, 1, out_T, latent_H, latent_W),
            dtype=video.dtype, device=video.device,
        )
        values = torch.zeros(
            (B, self.z_dim, out_T, latent_H, latent_W),
            dtype=video.dtype, device=video.device,
        )

        scale = float(self.upsampling_factor)
        bw_h = max(0, int(round((size_h - stride_h) / scale)))
        bw_w = max(0, int(round((size_w - stride_w) / scale)))

        for h, h_, w, w_ in tqdm(tasks, desc="VAE encoding"):
            hidden_states_batch = video[:, :, :, h:h_, w:w_]
            hidden_states_batch = self.model.encode(hidden_states_batch, self.scale)

            mask = self.build_mask(
                hidden_states_batch,
                is_bound=(h == 0, h_ >= H, w == 0, w_ >= W),
                border_width=(bw_h, bw_w),
            ).to(dtype=video.dtype)

            target_h = h // self.upsampling_factor
            target_w = w // self.upsampling_factor
            values[
                :, :, :,
                target_h:target_h + hidden_states_batch.shape[3],
                target_w:target_w + hidden_states_batch.shape[4],
            ] += hidden_states_batch * mask
            weight[
                :, :, :,
                target_h:target_h + hidden_states_batch.shape[3],
                target_w:target_w + hidden_states_batch.shape[4],
            ] += mask
        values = values / torch.clamp(weight, min=1e-6)
        return values

    vae_module.WanVideoVAE.tiled_encode = _batched_tiled_encode

    if hasattr(vae_module, "WanVideoVAE38"):
        vae_module.WanVideoVAE38.tiled_encode = _batched_tiled_encode

    logger.info("[patch] VAE tiled_encode batch support enabled")


def _build_tile_tasks(H, W, size_h, size_w, stride_h, stride_w):
    """Build spatial tile tasks (fallback when _tile_starts_1d_tasks unavailable)."""
    tasks = []
    for h in range(0, H, stride_h):
        if h - stride_h >= 0 and h - stride_h + size_h >= H:
            continue
        for w in range(0, W, stride_w):
            if w - stride_w >= 0 and w - stride_w + size_w >= W:
                continue
            tasks.append((h, h + size_h, w, w + size_w))
    return tasks


def _ensure_local_inductor_cache() -> None:
    """Redirect TorchInductor cache to node-local storage.

    On shared filesystems (BeeGFS/NFS), multiple ranks compiling the same
    kernel simultaneously corrupt the cached .so files.  This redirects the
    cache to /tmp which is node-local and avoids cross-rank conflicts.
    """
    import os
    import tempfile

    if "TORCHINDUCTOR_CACHE_DIR" in os.environ:
        return

    local_rank = os.environ.get("LOCAL_RANK", "0")
    job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    cache_dir = os.path.join(
        tempfile.gettempdir(),
        f"torchinductor_{job_id}_rank{local_rank}",
    )
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
    logger.info("[patch] TorchInductor cache → %s", cache_dir)


def _patch_compile_attention(compile_mode: str = "default") -> None:
    """Apply torch.compile to CausalWanSelfAttention sub-methods.

    Args:
        compile_mode: "default" (kernel fusion only, works with ZeRO-3) or
                      "reduce-overhead" (+ CUDA Graphs, requires FSDP2).
    """
    _ensure_local_inductor_cache()

    from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import (
        CausalWanSelfAttention,
    )

    methods_to_compile = [
        "_process_clean_image_only",
        "_process_state_blocks",
        "_process_noisy_image_blocks",
        "_process_noisy_action_blocks",
    ]

    compiled_count = 0
    for method_name in methods_to_compile:
        if not hasattr(CausalWanSelfAttention, method_name):
            logger.warning("[patch] CausalWanSelfAttention.%s not found, skipping", method_name)
            continue

        original = getattr(CausalWanSelfAttention, method_name)
        if getattr(original, "_rlinf_compiled", False):
            continue

        if compile_mode == "reduce-overhead":
            compiled = torch.compile(original, mode=compile_mode)
        else:
            compiled = torch.compile(
                original,
                options={"triton.cudagraphs": False},
            )
        compiled._rlinf_compiled = True
        setattr(CausalWanSelfAttention, method_name, compiled)
        compiled_count += 1

    logger.info("[patch] torch.compile(mode=%s) applied to %d attention methods", compile_mode, compiled_count)


def _patch_gradient_checkpointing_reentrant() -> None:
    """Patch _forward_train to support use_reentrant=True gradient checkpointing.

    When micro_batch_size > 1, the default use_reentrant=False can interact
    badly with CUDA graphs.  This patch adds use_reentrant=True support while
    preserving the action_attend_to_noisy_video parameter.
    """
    from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import (
        CausalWanModel,
    )
    from groot.vla.model.dreamzero.modules.wan2_1_submodule import sinusoidal_embedding_1d

    _original_forward_train = CausalWanModel._forward_train

    def _patched_forward_train(
        self,
        x,
        timestep,
        timestep_action,
        context,
        seq_len,
        clean_x=None,
        aug_t=None,
        y=None,
        clip_feature=None,
        action=None,
        state=None,
        embodiment_id=None,
        action_attend_to_noisy_video: bool = True,
    ):
        if self.model_type == "i2v":
            assert clip_feature is not None and y is not None

        if y is not None:
            x = torch.cat([x, y.to(dtype=x.dtype)], dim=1)

        x = self.patch_embedding(x)
        grid_size = torch.tensor(x.shape[2:], dtype=torch.long)
        freqs = self._create_freqs(grid_size=grid_size, start_frame=0)

        x = x.flatten(start_dim=2).transpose(1, 2)
        assert x.shape[1] == seq_len

        B = x.shape[0]
        F = timestep.shape[1]

        if action is not None:
            embodiment_id = (
                torch.tensor([0]).repeat(x.shape[0]).to(device=embodiment_id.device)
            )
            action_features = self.action_encoder(action, timestep_action, embodiment_id)
            action_length = action_features.shape[1]
            state_features = self.state_encoder(state, embodiment_id)
            action_register = torch.cat([action_features, state_features], dim=1)
            action_register_length = action_register.shape[1]
            x = torch.cat([x, action_register], dim=1)
        else:
            action_features = None
            action_length = None
            state_features = None
            action_register = None
            action_register_length = None

        timestep = timestep.unsqueeze(-1).expand(B, F, seq_len // F).reshape(B, -1)
        timestep_original = timestep.clone()

        if action is not None:
            assert timestep_action is not None
            assert state_features is not None
            stride = timestep_action.shape[1] // state_features.shape[1]
            timestep_state = timestep_action[:, ::stride]
            timestep = torch.cat([timestep, timestep_action, timestep_state], dim=1)

        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep.flatten()).type_as(x)
        )
        e = e.unflatten(dim=0, sizes=(B, -1))
        e0 = self.time_projection(e)
        e0 = e0.unflatten(dim=2, sizes=(6, self.dim))

        assert context.shape[1] == self.text_len
        context = self.text_embedding(context)
        if clip_feature is not None:
            clip_embedding = self.img_emb(clip_feature)
            context = torch.cat([clip_embedding, context], dim=1)

        if clean_x is not None:
            if y is not None:
                clean_x = torch.cat([clean_x, y.to(dtype=clean_x.dtype)], dim=1)
            clean_x = self.patch_embedding(clean_x)
            clean_x = clean_x.flatten(start_dim=2).transpose(1, 2)
            assert clean_x.shape[1] == seq_len

            x = torch.cat([clean_x, x], dim=1)

            if aug_t is None:
                aug_t = torch.zeros_like(timestep_original)

            e_clean = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, aug_t.flatten()).type_as(x)
            )
            e_clean = e_clean.unflatten(dim=0, sizes=timestep_original.shape)
            e0_clean = self.time_projection(e_clean)
            e0_clean = e0_clean.unflatten(dim=2, sizes=(6, self.dim))
            e0 = torch.cat([e0_clean, e0], dim=1)

        kwargs = {
            "e": e0,
            "freqs": freqs,
            "freqs_action": self.freqs_action,
            "freqs_state": self.freqs_state,
            "action_register_length": action_register_length,
            "context": context,
            "is_tf": clean_x is not None,
            "action_attend_to_noisy_video": action_attend_to_noisy_video,
        }

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                outputs, updated_kv_cache = module(*inputs, **kwargs)
                assert updated_kv_cache is None
                return outputs
            return custom_forward

        for block in self.blocks:
            use_ckpt = torch.is_grad_enabled() and self.gradient_checkpointing

            if use_ckpt:
                ckpt_use_reentrant = getattr(
                    self, "gradient_checkpointing_use_reentrant", False
                )
                if ckpt_use_reentrant:
                    x, _ = torch.utils.checkpoint.checkpoint(
                        block,
                        x,
                        e0,
                        freqs,
                        self.freqs_action,
                        self.freqs_state,
                        action_register_length,
                        context,
                        None,  # kv_cache
                        None,  # crossattn_cache
                        0,     # current_start_frame
                        clean_x is not None,  # is_tf
                        action_attend_to_noisy_video,
                        use_reentrant=True,
                    )
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x,
                        **kwargs,
                        use_reentrant=False,
                    )
            else:
                x, _ = block(x, **kwargs)

        if clean_x is not None:
            x = x[:, clean_x.shape[1]:]

        if action is not None:
            action_noise_pred = x[:, seq_len:seq_len + action_length]
            action_noise_pred = self.action_decoder(action_noise_pred, embodiment_id)
        else:
            action_noise_pred = None

        x_video = x[:, :seq_len]
        e_video = e[:, :seq_len]
        x_video = self.head(x_video, e_video.unsqueeze(2))
        video_noise_pred = self.unpatchify(x_video, grid_size)
        return video_noise_pred, action_noise_pred

    CausalWanModel._forward_train = _patched_forward_train
    logger.info("[patch] _forward_train patched with use_reentrant=True support")


def _patch_dynamo_config() -> None:
    """Raise torch._dynamo limits for DreamZero flow scheduler torch.compile.

    FlowUniPCMultistepScheduler.multistep_uni_p_bh_update triggers recompiles
    when tensor ranks change across denoising steps (3D action vs 5D video).
    """
    _dynamo = torch._dynamo.config
    if hasattr(_dynamo, "cache_size_limit"):
        _dynamo.cache_size_limit = max(getattr(_dynamo, "cache_size_limit", 8), 1000)
    if hasattr(_dynamo, "recompile_limit"):
        _dynamo.recompile_limit = max(getattr(_dynamo, "recompile_limit", 8), 800)
    if hasattr(_dynamo, "accumulated_cache_size_limit"):
        _dynamo.accumulated_cache_size_limit = max(
            getattr(_dynamo, "accumulated_cache_size_limit", 8), 1000
        )
    if hasattr(_dynamo, "accumulated_recompile_limit"):
        _dynamo.accumulated_recompile_limit = max(
            getattr(_dynamo, "accumulated_recompile_limit", 8), 2000
        )
    logger.info("[patch] torch._dynamo config limits raised")


def apply_training_patches(
    *,
    enable_vae_batch: bool = True,
    enable_compile_attention: bool = True,
    compile_mode: str = "default",
    enable_reentrant_ckpt: bool = True,
    enable_dynamo_config: bool = True,
) -> None:
    """Apply all RLinf-derived training acceleration patches.

    Safe to call multiple times (idempotent).  Call before model instantiation.
    """
    global _PATCHES_APPLIED
    if _PATCHES_APPLIED:
        return
    _PATCHES_APPLIED = True

    if enable_dynamo_config:
        _patch_dynamo_config()

    if enable_vae_batch:
        _patch_vae_batch_encode()
        _patch_tiled_encode_batch_support()

    if enable_compile_attention:
        _patch_compile_attention(compile_mode=compile_mode)

    if enable_reentrant_ckpt:
        _patch_gradient_checkpointing_reentrant()

    logger.info("[patch] All RLinf training acceleration patches applied")


def promote_scalar_params_to_1d(model: torch.nn.Module) -> None:
    """FSDP does not support 0-d parameters; promote scalar Parameters to shape=[1].

    Call after model construction and weight loading, before FSDP wrapping.
    Ported from RLinf: rlinf/models/embodiment/dreamzero/__init__.py
    """
    scalar_param_names = [name for name, p in model.named_parameters() if p.ndim == 0]
    for full_name in scalar_param_names:
        if "." in full_name:
            module_name, param_name = full_name.rsplit(".", 1)
            module = model.get_submodule(module_name)
        else:
            module = model
            param_name = full_name

        old_p = getattr(module, param_name)
        new_p = torch.nn.Parameter(
            old_p.detach().reshape(1),
            requires_grad=old_p.requires_grad,
        )
        setattr(module, param_name, new_p)

    model._promoted_scalar_params = set(scalar_param_names)
    if scalar_param_names:
        logger.info("[patch] Promoted %d scalar params to 1-d for FSDP: %s", len(scalar_param_names), scalar_param_names)
