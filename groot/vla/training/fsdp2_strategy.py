"""FSDP2 strategy for DreamZero VLA training.

Adapted from RLinf's FSDP2Strategy — decoupled from the RLinf Worker/Config
system so it works with HuggingFace Trainer.
"""

import logging
from contextlib import nullcontext
from typing import ContextManager, Optional, Union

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
    clip_grad_by_total_norm_,
    create_device_mesh,
    get_grad_norm,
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
    """Encapsulates FSDP2 wrap, grad-sync, and grad-clip logic.

    Args:
        param_dtype: Parameter precision ("bf16", "fp32", …).
        reduce_dtype: Gradient reduce precision.
        cpu_offload: Whether to offload params/grads to CPU.
        reshard_after_forward: Whether to reshard after forward.
        grad_clip_norm: Max gradient norm (0 = disabled).
        enable_gradient_accumulation: If True, use ``set_requires_gradient_sync``
            to skip reduce-scatter on non-final micro-batches.
    """

    def __init__(
        self,
        param_dtype: str = "bf16",
        reduce_dtype: str = "bf16",
        cpu_offload: bool = False,
        reshard_after_forward: bool = True,
        grad_clip_norm: float = 1.0,
        enable_gradient_accumulation: bool = True,
    ):
        self.param_dtype = DTYPE_MAP[param_dtype]
        self.reduce_dtype = DTYPE_MAP[reduce_dtype]
        self.cpu_offload = cpu_offload
        self.reshard_after_forward = reshard_after_forward
        self.grad_clip_norm = grad_clip_norm
        self.enable_gradient_accumulation = enable_gradient_accumulation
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

    def clip_grad_norm_(
        self, model: FSDPModule, norm_type: float = 2.0
    ) -> float:
        """Clip gradients and return pre-clip total norm."""
        if self.grad_clip_norm <= 0:
            return 0.0
        total_norm = get_grad_norm(
            list(model.parameters()),
            dp_group=self._dp_group,
            norm_type=norm_type,
        )
        clip_grad_by_total_norm_(
            list(model.parameters()),
            max_grad_norm=self.grad_clip_norm,
            total_norm=total_norm,
        )
        return total_norm
