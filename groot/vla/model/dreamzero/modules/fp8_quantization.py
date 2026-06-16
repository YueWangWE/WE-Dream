"""Load-time low-precision quantization for the DreamZero DiT (CausalWanModel).

Streaming / per-block quantization: each transformer block is moved to the GPU
and quantized individually, so the full bf16 DiT (~33GB for the 16.48B model) is
never materialized on the GPU all at once. This is required to fit on a 32GB RTX
5090 -- the naive "load bf16 then quantize" path would OOM during the one-shot
``model.to(cuda)`` because it peaks at the full bf16 footprint first.

Backend: torchao. ``quantize_`` swaps the ``nn.Linear`` weights of the DiT blocks
(q/k/v/o + cross-attn + ffn) in place; attention and the KV cache stay bf16, as
does everything outside the blocks (norms, embeddings, head). Supported modes:

  fp8 (8-bit, ~16.8GB DiT):
    "dynamic"          fp8 weight + dynamic fp8 activation -- real fp8 GEMM
                       (``torch._scaled_mm``), torch.compile friendly.
    "weight_only"      fp8 weight, bf16 activation -- pure memory/bandwidth win.
  int8 (8-bit, ~16.8GB DiT -- same footprint as fp8, here for accuracy/speed A/B):
    "int8_dynamic"     int8 weight + dynamic int8 activation (W8A8 integer GEMM).
    "int8_weight_only" int8 weight, bf16 activation.
  int4 (4-bit, ~8.4GB DiT -- the real memory lever to also fit `normal` in 32GB):
    "int4_weight_only" int4 grouped weight (tinygemm), bf16 activation. No W4A4
                       integer GEMM, so like fp8 weight_only it mainly saves
                       memory/bandwidth and does NOT speed up small (action_only)
                       GEMMs. Expect a larger accuracy hit than 8-bit -- verify L1.

NOTE: torchao's fp8/int8-dynamic quantization requires CUDA (compute capability
>= 8.9); it cannot run on CPU, which is exactly why we quantize block-by-block on
the GPU instead of quantizing on CPU and then moving.
"""
from __future__ import annotations

import torch
import torch.nn as nn

QUANT_MODES = (
    "dynamic", "weight_only",            # fp8
    "int8_dynamic", "int8_weight_only",  # int8 (same 8-bit footprint as fp8)
    "int4_weight_only",                  # int4 (~half of fp8)
)

# int4 tinygemm packs weights in groups along in_features; in_features must be a
# multiple of this. dim=5120 (/128=40) and ffn=13824 (/128=108) qualify; any
# block Linear that doesn't is left in bf16.
INT4_GROUP_SIZE = 128


def _int4_config(group_size: int):
    """int4 weight-only config using the built-in tinygemm tile-packed path.

    torchao >= 0.14's default Int4WeightOnlyConfig is version=2 + PLAIN packing,
    whose ``Int4Tensor.from_hp`` requires the external ``mslk`` (fbgemm-genai)
    kernels (``ImportError: Requires mslk >= 1.0.0``). We instead force
    ``TILE_PACKED_TO_4D`` packing, which uses the in-tree
    ``torch.ops.aten._weight_int4pack_mm`` tinygemm kernel (bf16 activation, no
    extra deps). Falls back to the legacy version=1 layout on older torchao.
    """
    from torchao.quantization import Int4WeightOnlyConfig
    try:
        try:
            from torchao.quantization import Int4PackingFormat
        except ImportError:
            from torchao.quantization.quantize_.workflows.int4.int4_packing_format import (
                Int4PackingFormat,
            )
        return Int4WeightOnlyConfig(
            group_size=group_size,
            int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D,
        )
    except (ImportError, TypeError):
        # Older torchao without int4_packing_format: version=1 tinygemm layout.
        return Int4WeightOnlyConfig(group_size=group_size)


def _make_config(mode: str):
    """Map a mode string to a torchao quantization config."""
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8WeightOnlyConfig,
        Int8DynamicActivationInt8WeightConfig,
        Int8WeightOnlyConfig,
    )
    if mode == "dynamic":
        return Float8DynamicActivationFloat8WeightConfig()
    if mode == "weight_only":
        return Float8WeightOnlyConfig()
    if mode == "int8_dynamic":
        return Int8DynamicActivationInt8WeightConfig()
    if mode == "int8_weight_only":
        return Int8WeightOnlyConfig()
    if mode == "int4_weight_only":
        return _int4_config(INT4_GROUP_SIZE)
    raise ValueError(f"quant mode must be one of {QUANT_MODES}, got {mode!r}")


def _make_filter(mode: str):
    """Return the ``filter_fn`` deciding which Linears to quantize for ``mode``.

    Both ``torch._scaled_mm`` (fp8) and int8 need 16-aligned dims; int4 tinygemm
    additionally needs in_features divisible by the group size.
    """
    if mode == "int4_weight_only":
        def _f(module: nn.Module, fqn: str = "") -> bool:
            return (
                isinstance(module, nn.Linear)
                and module.in_features % INT4_GROUP_SIZE == 0
                and module.out_features % 16 == 0
            )
        return _f

    def _f(module: nn.Module, fqn: str = "") -> bool:
        return (
            isinstance(module, nn.Linear)
            and module.in_features % 16 == 0
            and module.out_features % 16 == 0
        )
    return _f


def quantize_dit_streaming(
    module: nn.Module, device, mode: str = "dynamic", label: str = "DiT"
) -> int:
    """Quantize ``module.blocks`` one block at a time on ``device``.

    Works for any module exposing a ``.blocks`` ``nn.ModuleList`` of transformer
    layers -- the DiT (``CausalWanModel``) or the T5 text encoder
    (``WanTextEncoder``). Streaming keeps the peak at quantized-resident + one
    transient bf16 block, never the full bf16 module.

    Args:
        module: module with a ``.blocks`` ModuleList of transformer blocks.
        device: target CUDA device (e.g. "cuda" or torch.device).
        mode: one of ``QUANT_MODES`` (see module docstring).
        label: short name for logging (e.g. "DiT", "T5").

    Returns:
        Number of ``nn.Linear`` layers quantized.
    """
    if mode not in QUANT_MODES:
        raise ValueError(f"quant mode must be one of {QUANT_MODES}, got {mode!r}")

    from torchao.quantization import quantize_

    cfg = _make_config(mode)
    linear_filter = _make_filter(mode)

    if not hasattr(module, "blocks"):
        raise AttributeError(
            f"quantize_dit_streaming expects a module with a .blocks ModuleList, "
            f"got {type(module).__name__}"
        )

    blocks = module.blocks
    n_quantized = 0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for blk in blocks:
        # Move ONE block (bf16) to GPU, quantize it in place (bf16 weights freed),
        # keep it on GPU. Peak stays at quantized-resident + one transient bf16
        # block, never the full bf16 module.
        blk.to(device)
        n_quantized += sum(1 for m in blk.modules() if linear_filter(m))
        quantize_(blk, cfg, filter_fn=linear_filter)

    # Move the (small) non-block parts (embeddings / head / norms / freqs) to GPU
    # too; already-quantized blocks are no-ops here.
    module.to(device)

    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / 1e9
        resident = torch.cuda.memory_allocated(device) / 1e9
        print(
            f"[quant] streaming-quantized {n_quantized} Linear layers across "
            f"{len(blocks)} {label} blocks (mode={mode}); "
            f"resident after quant={resident:.2f} GB, load peak={peak:.2f} GB"
        )
    else:
        print(f"[quant] quantized {n_quantized} {label} Linear layers (mode={mode})")

    return n_quantized


# Backward-compat alias (the function now covers fp8/int8/int4, not just fp8).
quantize_dit_fp8_streaming = quantize_dit_streaming
