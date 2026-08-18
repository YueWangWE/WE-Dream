"""FSDP2 utilities adapted from RLinf (rlinf/hybrid_engines/fsdp/).

Provides device mesh creation, model wrapping (``apply_fsdp2_to_model``) and
sharded checkpoint I/O built on ``torch.distributed.checkpoint``.

Gradient clipping is deliberately *not* implemented here: HuggingFace Trainer
routes it through ``accelerator.clip_grad_norm_`` →
``torch.nn.utils.clip_grad_norm_``, which is DTensor-aware and performs the
cross-rank reduction itself.  A second implementation would only risk
diverging from the one that actually runs.
"""

import logging
import os
from typing import Iterable, Optional

import torch
from packaging import version
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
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
# Full state dict extraction (for HuggingFace-format export)
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_fsdp2_full_state_dict(model: torch.nn.Module, offload_to_cpu: bool = True):
    """Gather full (unsharded) state dict from an FSDP2 model.

    Uses the DCP (Distributed Checkpoint) API which is the correct interface
    for FSDP2 (``fully_shard``).  This is a **collective** operation — all
    ranks must call it.  Each rank receives the full state dict.

    All-gathering ~90 GB of parameters is slow; prefer the sharded helpers
    below for periodic checkpoints and reserve this for the final export.
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )

    opts = StateDictOptions(full_state_dict=True, cpu_offload=offload_to_cpu)
    return get_model_state_dict(model=model, options=opts)


# ---------------------------------------------------------------------------
# Sharded checkpoint I/O
# ---------------------------------------------------------------------------
#
# Every rank writes only the shard it already owns, so there is no all-gather
# and no single-writer bottleneck.  The resulting checkpoint is resharding-
# aware: it can be loaded back on a different number of GPUs.

MODEL_DCP_DIR = "model_dcp"
OPTIM_DCP_DIR = "optim_dcp"


def has_sharded_checkpoint(checkpoint_dir: str, subdir: str) -> bool:
    """True if *checkpoint_dir* holds a readable DCP checkpoint under *subdir*."""
    path = os.path.join(checkpoint_dir, subdir)
    return os.path.isfile(os.path.join(path, ".metadata"))


@torch.no_grad()
def save_sharded_model(model: torch.nn.Module, checkpoint_dir: str) -> str:
    """Write the model's own shards to ``<checkpoint_dir>/model_dcp``."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    path = os.path.join(checkpoint_dir, MODEL_DCP_DIR)
    dcp.save({"model": get_model_state_dict(model)}, checkpoint_id=path)
    return path


@torch.no_grad()
def load_sharded_model(model: torch.nn.Module, checkpoint_dir: str) -> None:
    """Load ``<checkpoint_dir>/model_dcp`` back into an FSDP2-wrapped model."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        get_model_state_dict,
        set_model_state_dict,
    )

    state_dict = get_model_state_dict(model)
    dcp.load({"model": state_dict}, checkpoint_id=os.path.join(checkpoint_dir, MODEL_DCP_DIR))
    set_model_state_dict(model, state_dict)


@torch.no_grad()
def save_sharded_optimizer(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, checkpoint_dir: str
) -> str:
    """Write the optimizer's own shards to ``<checkpoint_dir>/optim_dcp``."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

    path = os.path.join(checkpoint_dir, OPTIM_DCP_DIR)
    dcp.save({"optim": get_optimizer_state_dict(model, optimizer)}, checkpoint_id=path)
    return path


@torch.no_grad()
def load_sharded_optimizer(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, checkpoint_dir: str
) -> None:
    """Load ``<checkpoint_dir>/optim_dcp`` back into the optimizer."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        get_optimizer_state_dict,
        set_optimizer_state_dict,
    )

    state_dict = get_optimizer_state_dict(model, optimizer)
    dcp.load({"optim": state_dict}, checkpoint_id=os.path.join(checkpoint_dir, OPTIM_DCP_DIR))
    set_optimizer_state_dict(model, optimizer, state_dict)
