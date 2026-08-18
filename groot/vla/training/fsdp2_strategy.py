"""FSDP2 strategy for DreamZero VLA training.

Adapted from RLinf's FSDP2Strategy — decoupled from the RLinf Worker/Config
system so it works with HuggingFace Trainer.
"""

import logging
from contextlib import nullcontext
from typing import ContextManager, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

from groot.vla.training.fsdp_utils import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    OffloadPolicy,
    apply_fsdp2_to_model,
    create_device_mesh,
)

logger = logging.getLogger(__name__)

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


class FSDP2Strategy:
    """Encapsulates FSDP2 wrapping, gradient sync, and checkpoint policy.

    Args:
        param_dtype: Parameter precision ("bf16", "fp32", …).
        reduce_dtype: Gradient reduce precision.
        cpu_offload: Whether to offload params/grads to CPU.
        reshard_after_forward: Whether to reshard after forward.
        enable_gradient_accumulation: If True, use ``set_requires_gradient_sync``
            to skip reduce-scatter on non-final micro-batches.
        sharded_checkpoint: Write DCP sharded checkpoints, where every rank
            stores only what it owns, instead of all-gathering the full state
            onto rank 0.
        save_hf_safetensors: Also export HuggingFace-format safetensors on every
            save.  Requires a full all-gather, so it roughly triples save time.

    Gradient clipping is handled by HuggingFace Trainer via
    ``torch.nn.utils.clip_grad_norm_``, which already understands DTensor.
    """

    def __init__(
        self,
        param_dtype: str = "bf16",
        reduce_dtype: str = "bf16",
        cpu_offload: bool = False,
        reshard_after_forward: bool = True,
        enable_gradient_accumulation: bool = True,
        sharded_checkpoint: bool = True,
        save_hf_safetensors: bool = False,
    ):
        self.param_dtype = DTYPE_MAP[param_dtype]
        self.reduce_dtype = DTYPE_MAP[reduce_dtype]
        self.cpu_offload = cpu_offload
        self.reshard_after_forward = reshard_after_forward
        self.enable_gradient_accumulation = enable_gradient_accumulation
        self.sharded_checkpoint = sharded_checkpoint
        self.save_hf_safetensors = save_hf_safetensors
        self._dp_group: Optional[dist.ProcessGroup] = None

    def setup(self, world_size: int) -> DeviceMesh:
        """Create device mesh and store the FSDP process group."""
        device_mesh = create_device_mesh(world_size)
        self._dp_group = device_mesh.get_group("fsdp")
        return device_mesh

    def wrap_model(self, model: nn.Module, device_mesh: DeviceMesh) -> FSDPModule:
        """Wrap *model* with FSDP2 fully_shard."""
        mp_policy = MixedPrecisionPolicy(
            param_dtype=self.param_dtype,
            reduce_dtype=self.reduce_dtype,
            cast_forward_inputs=True,
        )
        offload_policy = (
            CPUOffloadPolicy(pin_memory=True) if self.cpu_offload else OffloadPolicy()
        )
        fsdp_model = apply_fsdp2_to_model(
            module=model,
            device_mesh=device_mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=self.reshard_after_forward,
        )
        logger.info(
            "[FSDP2] Model wrapped: param_dtype=%s, reduce_dtype=%s, offload=%s",
            self.param_dtype, self.reduce_dtype, self.cpu_offload,
        )
        return fsdp_model

    def before_micro_batch(
        self, model: FSDPModule, is_last_micro_batch: bool
    ) -> ContextManager:
        """Control gradient sync for gradient accumulation.

        On non-final micro-batches, disable reduce-scatter to save
        communication. Re-enable on the last micro-batch.
        """
        if not self.enable_gradient_accumulation:
            return nullcontext()
        model.set_requires_gradient_sync(is_last_micro_batch)
        return nullcontext()
