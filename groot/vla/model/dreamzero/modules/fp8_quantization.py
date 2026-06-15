"""Load-time FP8 quantization for the DreamZero DiT (CausalWanModel).

Streaming / per-block quantization: each transformer block is moved to the GPU
and quantized to FP8 individually, so the full bf16 DiT (~33GB for the 16.48B
model) is never materialized on the GPU all at once. This is required to fit on
a 32GB RTX 5090 -- the naive "load bf16 then quantize" path would OOM during the
one-shot ``model.to(cuda)`` because it peaks at the full bf16 footprint first.

Backend: torchao (``Float8DynamicActivationFloat8WeightConfig`` /
``Float8WeightOnlyConfig``), built on ``torch._scaled_mm`` -- torch.compile
friendly (no graph breaks), so the FP8 GEMMs live inside the same
reduce-overhead cudagraph as the bf16 path. This mirrors the benchmark's
``--fp8-backend torchao`` path. Only the ``nn.Linear`` GEMMs in the DiT blocks
(q/k/v/o + cross-attn + ffn) are quantized; attention and the KV cache stay
bf16, as does everything outside the blocks (norms, embeddings, head).

NOTE: torchao's FP8 quantization requires CUDA (compute capability >= 8.9); it
cannot run on CPU, which is exactly why we quantize block-by-block on the GPU
instead of quantizing on CPU and then moving.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# torch._scaled_mm needs both matmul dims 16-aligned; the DiT block GEMMs
# (dim=5120, ffn=13824, q/k/v/o) all are, but filter defensively.
QUANT_MODES = ("dynamic", "weight_only")


def _fp8_linear_filter(module: nn.Module, fqn: str = "") -> bool:
    return (
        isinstance(module, nn.Linear)
        and module.in_features % 16 == 0
        and module.out_features % 16 == 0
    )


def quantize_dit_fp8_streaming(dit_model: nn.Module, device, mode: str = "dynamic") -> int:
    """FP8-quantize ``dit_model.blocks`` one block at a time on ``device``.

    Args:
        dit_model: the ``CausalWanModel`` (``action_head.model``); must expose
            ``.blocks`` (an ``nn.ModuleList`` of transformer blocks).
        device: target CUDA device (e.g. "cuda" or torch.device).
        mode: "dynamic" (fp8 weight + dynamic fp8 activation; real fp8 GEMM) or
            "weight_only" (fp8 weight, bf16 activation; pure memory/bandwidth win).

    Returns:
        Number of ``nn.Linear`` layers quantized.
    """
    if mode not in QUANT_MODES:
        raise ValueError(f"fp8 mode must be one of {QUANT_MODES}, got {mode!r}")

    from torchao.quantization import (
        quantize_,
        Float8DynamicActivationFloat8WeightConfig,
        Float8WeightOnlyConfig,
    )

    cfg = (
        Float8WeightOnlyConfig()
        if mode == "weight_only"
        else Float8DynamicActivationFloat8WeightConfig()
    )

    if not hasattr(dit_model, "blocks"):
        raise AttributeError(
            "quantize_dit_fp8_streaming expects a CausalWanModel with a .blocks "
            f"ModuleList, got {type(dit_model).__name__}"
        )

    blocks = dit_model.blocks
    n_quantized = 0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for blk in blocks:
        # Move ONE block (bf16, ~0.4GB) to GPU, quantize it to fp8 in place
        # (bf16 weights freed), keep it on GPU. Peak stays at fp8-resident +
        # one transient bf16 block, never the full bf16 DiT.
        blk.to(device)
        n_quantized += sum(1 for m in blk.modules() if _fp8_linear_filter(m))
        quantize_(blk, cfg, filter_fn=_fp8_linear_filter)

    # Move the (small) non-block parts of the DiT (embeddings / head / freqs)
    # to GPU too; already-quantized blocks are no-ops here.
    dit_model.to(device)

    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / 1e9
        resident = torch.cuda.memory_allocated(device) / 1e9
        print(
            f"[fp8] streaming-quantized {n_quantized} Linear layers across "
            f"{len(blocks)} DiT blocks (mode={mode}); "
            f"resident after quant={resident:.2f} GB, load peak={peak:.2f} GB"
        )
    else:
        print(f"[fp8] quantized {n_quantized} Linear layers (mode={mode})")

    return n_quantized
