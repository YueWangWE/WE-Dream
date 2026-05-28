"""FSDP2 utilities adapted from RLinf (rlinf/hybrid_engines/fsdp/).

Provides device mesh creation, model wrapping (apply_fsdp2_to_model),
gradient norm calculation, and gradient clipping — all without RLinf
Worker/Cluster/config dependencies.
"""

import functools
import logging
import warnings
from typing import Iterable, Optional, Union

import torch
import torch.distributed as dist
from packaging import version
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.optim import Optimizer
from transformers.trainer_pt_utils import get_module_class_from_name

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Version-aware FSDP2 imports (PyTorch ≥ 2.4)
# ---------------------------------------------------------------------------
_torch_ver = version.parse(torch.__version__.split("+", 1)[0])

if _torch_ver >= version.parse("2.6.0"):
    from torch.distributed.fsdp import (
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        OffloadPolicy,
        fully_shard,
    )
elif _torch_ver >= version.parse("2.4.0"):
    from torch.distributed._composable.fsdp import (
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        OffloadPolicy,
        fully_shard,
    )
else:
    raise ImportError(
        f"FSDP2 requires PyTorch >= 2.4, got {torch.__version__}"
    )

try:
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor


# ---------------------------------------------------------------------------
# Device mesh
# ---------------------------------------------------------------------------

def create_device_mesh(world_size: int) -> DeviceMesh:
    return init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=["fsdp"])


# ---------------------------------------------------------------------------
# FSDP2 model wrapping
# ---------------------------------------------------------------------------

def _normalize_wrap_targets(value):
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable) and not isinstance(value, str):
        return list(value)
    return [value]


def _resolve_module_classes(module, class_names):
    resolved = set()
    for name in _normalize_wrap_targets(class_names) or []:
        cls = get_module_class_from_name(module, name)
        if cls is None:
            raise RuntimeError(f"Module class '{name}' not found in model")
        resolved.add(cls)
    return resolved


def _fsdp2_supports_ignored_params() -> bool:
    try:
        v = torch.__version__.split("+", 1)[0]
        return version.parse(v) >= version.parse("2.7.0")
    except Exception:
        return False


def apply_fsdp2_to_model(
    module: torch.nn.Module,
    device_mesh: DeviceMesh,
    mp_policy: MixedPrecisionPolicy,
    offload_policy=None,
    reshard_after_forward: bool = True,
) -> FSDPModule:
    """Apply FSDP2 ``fully_shard`` to *module* using ``_no_split_modules``.

    Child modules whose class name appears in ``module._no_split_modules``
    are wrapped inside-out, then the root module is wrapped.
    """
    if offload_policy is None:
        offload_policy = OffloadPolicy()

    no_split_names = getattr(module, "_no_split_modules", None)
    if not no_split_names:
        raise ValueError(
            "Model must define `_no_split_modules` for FSDP2 wrapping. "
            f"Got: {type(module).__name__}"
        )

    cls_names = set(_normalize_wrap_targets(no_split_names))
    tie_word_embeddings = getattr(
        getattr(module, "config", None), "tie_word_embeddings", False
    )

    modules_to_shard = []
    for name, submodule in module.named_modules():
        if (
            submodule.__class__.__name__ in cls_names
            or (isinstance(submodule, torch.nn.Embedding) and not tie_word_embeddings)
        ):
            modules_to_shard.append((name, submodule))

    # Inside-out: wrap children before parents.
    for name, submodule in reversed(modules_to_shard):
        fully_shard(
            submodule,
            mesh=device_mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=reshard_after_forward,
        )

    root_kwargs = {
        "mesh": device_mesh,
        "mp_policy": mp_policy,
        "offload_policy": offload_policy,
        "reshard_after_forward": False,
    }
    return fully_shard(module, **root_kwargs)


# ---------------------------------------------------------------------------
# Gradient norm & clipping
# ---------------------------------------------------------------------------

def _to_local_if_dtensor(tensor):
    with torch.no_grad():
        return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@torch.no_grad()
def get_grad_norm(
    parameters,
    dp_group: Optional[dist.ProcessGroup] = None,
    norm_type: float = 2.0,
    dtype: torch.dtype = torch.float32,
) -> float:
    """Compute total gradient norm across all FSDP ranks."""
    if isinstance(parameters, (torch.Tensor, DTensor)):
        parameters = [parameters]

    grads = [
        _to_local_if_dtensor(p.grad.detach()).to(dtype)
        for p in parameters
        if p.grad is not None
    ]
    if not grads:
        return 0.0

    norm_type = float(norm_type)
    if norm_type == float("inf"):
        total_norm = max(g.abs().max().item() for g in grads)
        t = torch.tensor([total_norm], dtype=torch.float, device="cuda")
        if dp_group is not None:
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=dp_group)
        return t[0].item()

    total_norm = sum(torch.norm(g, norm_type) ** norm_type for g in grads)
    if not isinstance(total_norm, torch.Tensor):
        total_norm = torch.tensor(float(total_norm), dtype=torch.float, device=grads[0].device)
    else:
        total_norm = total_norm.to(device=grads[0].device)

    if dp_group is not None:
        dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=dp_group)

    return float(total_norm.item() ** (1.0 / norm_type))


@torch.no_grad()
def clip_grad_by_total_norm_(
    parameters,
    max_grad_norm: float,
    total_norm: float,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Clip gradients by pre-computed total norm (works on DTensor shards)."""
    if isinstance(parameters, (torch.Tensor, DTensor)):
        parameters = [parameters]

    grads = [
        _to_local_if_dtensor(p.grad.detach()).to(dtype)
        for p in parameters
        if p.grad is not None
    ]
    clip_coeff = max_grad_norm / (total_norm + 1e-6)
    if clip_coeff < 1.0:
        for g in grads:
            g.mul_(clip_coeff)


# ---------------------------------------------------------------------------
# Full state dict extraction (for checkpoint export)
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_fsdp2_full_state_dict(model: torch.nn.Module, offload_to_cpu: bool = True):
    """Gather full (unsharded) state dict from an FSDP2 model.

    Uses the DCP (Distributed Checkpoint) API which is the correct interface
    for FSDP2 (``fully_shard``).  This is a **collective** operation — all
    ranks must call it.  Each rank receives the full state dict.
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )

    opts = StateDictOptions(full_state_dict=True, cpu_offload=offload_to_cpu)
    return get_model_state_dict(model=model, options=opts)
