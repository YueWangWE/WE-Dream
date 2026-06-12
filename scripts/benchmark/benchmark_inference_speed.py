#!/usr/bin/env python
"""Standalone inference-speed benchmark for the DreamZero causal-chunk DiT.

Goal: measure raw autoregressive inference speed of the core diffusion
transformer (``CausalWanModel``) WITHOUT loading any checkpoint or any of
the heavy one-shot encoders (UMT5 text / CLIP image / VAE). The model is
randomly initialised and fed fake, correctly-shaped inputs that mimic what
the action head produces during a real rollout: a per-step image latent +
state + action register, conditioned on cached CLIP/text embeddings.

Why the DiT only: text/image/VAE encoders run once per observation and are
cached across the diffusion loop, so they are not on the per-step hot path.
The DiT is invoked ``num_inference_steps`` times per autoregressive frame and
is where ~all the latency goes, and where the FlashDreams optimisations apply.

Two inference modes are benchmarked (see ``--mode``), matching the
``g1_sonic_client.py --action-only`` switch:
  * normal      : full video+action denoise (the whole DiT, with CFG).
  * action_only : video generation is skipped; only action/state tokens denoise
                  against the cached clean frames (much cheaper, skip_cfg).

Defaults match the deployed serving config (g1_sonic_server.py): attention
backend TE, NUM_DIT_STEPS=8 denoise calls per block, single-GPU CFG=2 passes
for normal mode. Model shape defaults follow a deployed checkpoint's
``config.json`` -> ``diffusion_model_cfg`` (use --config-json for an exact match).

Usage examples
--------------
Exact match to a deployed checkpoint (recommended), both modes:
    python scripts/benchmark/benchmark_inference_speed.py \
        --config-json <g1_sonic checkpoint>/config.json --compile

Only the action-only (video-skipped) mode:
    python scripts/benchmark/benchmark_inference_speed.py --mode action_only --compile

Baseline vs Triton RoPE:
    python scripts/benchmark/benchmark_inference_speed.py --compile
    python scripts/benchmark/benchmark_inference_speed.py --compile --triton-rope

The script also runs a numerical self-check comparing the Triton RoPE output
against the reference polar RoPE before timing, so a wrong wiring fails loudly
instead of silently producing garbage.
"""

from __future__ import annotations

import argparse
import getpass
import os
import statistics
import tempfile
import time


def _setup_writable_caches() -> None:
    """Point Triton / Inductor caches at a writable dir.

    On some cluster nodes ``$HOME`` is read-only inside the login shell, so
    Triton's default ``$HOME/.triton`` cache write fails with PermissionError.
    Default to a per-user dir under the system temp dir (usually ``/tmp``).
    Override via ``DREAMZERO_CACHE_DIR`` (or set TRITON_CACHE_DIR yourself).
    """
    root = os.environ.get(
        "DREAMZERO_CACHE_DIR",
        os.path.join(tempfile.gettempdir(), f"dreamzero_cache_{getpass.getuser()}"),
    )
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "triton"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(root, "inductor"))
    for d in (os.environ["TRITON_CACHE_DIR"], os.environ["TORCHINDUCTOR_CACHE_DIR"]):
        os.makedirs(d, exist_ok=True)
    return root


def _ensure_nvidia_libs_loadable(backend: str) -> None:
    """Put pip NVIDIA libs (cudnn/cublas/...) on LD_LIBRARY_PATH for TransformerEngine.

    When ATTENTION_BACKEND=TE, the model imports ``transformer_engine``, which
    dlopens ``libcudnn_graph.so.9`` etc. by soname. If the ``nvidia/*/lib`` dirs
    aren't on LD_LIBRARY_PATH the import raises OSError -- and the model code only
    catches ModuleNotFoundError, so the whole run crashes instead of falling back
    to FA2. LD_LIBRARY_PATH must be set before the process starts, so we set it
    and re-exec once (guarded against an infinite loop).

    The conda activate.d hook does the same permanently; this is a safety net so
    the benchmark works even if the env wasn't re-activated after installing TE.
    """
    import glob
    import sys
    import sysconfig

    if backend != "TE" or os.environ.get("DREAMZERO_LD_REEXEC") == "1":
        return
    sp = sysconfig.get_paths()["purelib"]
    nv_dirs = sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
    if not nv_dirs:
        return
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    if all(d in cur.split(":") for d in nv_dirs):
        return
    os.environ["LD_LIBRARY_PATH"] = ":".join(nv_dirs) + (f":{cur}" if cur else "")
    os.environ["DREAMZERO_LD_REEXEC"] = "1"
    print(f"[te-libs] added {len(nv_dirs)} nvidia/*/lib dirs to LD_LIBRARY_PATH; re-exec for TE.")
    os.execv(sys.executable, [sys.executable] + sys.argv)


def _ldconfig_libcuda_dirs() -> list[str]:
    """Directories containing libcuda from the dynamic linker cache (best effort)."""
    import subprocess

    dirs: list[str] = []
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True,
                             timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return dirs
    for line in out.splitlines():
        if "libcuda.so" in line and "=>" in line:
            path = line.split("=>", 1)[1].strip()
            d = os.path.dirname(path)
            if d:
                dirs.append(d)
    return dirs


def _ensure_libcuda_linkable(cache_root: str) -> None:
    """Make sure the linker can resolve ``-lcuda`` for torch.compile / Inductor.

    Inductor links a small C++ launcher against the CUDA Driver API (``-lcuda``).
    Many containers mount only the versioned driver lib (``libcuda.so.1``) and not
    the unversioned dev symlink (``libcuda.so``) that the linker needs, and the
    driver dir is often not on ``LIBRARY_PATH`` — hence
    ``/usr/bin/ld: cannot find -lcuda``.

    Strategy (no root required):
      1. If some dir on LIBRARY_PATH already has ``libcuda.so``, do nothing.
      2. Else find an unversioned ``libcuda.so`` (CUDA toolkit stubs or driver
         dir) and prepend its dir to LIBRARY_PATH.
      3. Else find ``libcuda.so.1`` and symlink it as ``libcuda.so`` in a
         writable dir, then prepend that dir. Linking against the stub/driver is
         safe because the real driver is loaded at runtime.
    """
    import glob

    def _has(d: str, name: str) -> bool:
        return bool(d) and os.path.exists(os.path.join(d, name))

    if any(_has(d, "libcuda.so") for d in os.environ.get("LIBRARY_PATH", "").split(":")):
        return

    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    search: list[str] = []
    if cuda_home:
        search += [f"{cuda_home}/lib64/stubs",
                   f"{cuda_home}/targets/x86_64-linux/lib/stubs"]
    # Dirs reported by the dynamic linker cache — the most reliable source for the
    # driver lib wherever the container/runtime injected it.
    search += _ldconfig_libcuda_dirs()
    search += sorted(glob.glob("/usr/local/cuda*/targets/x86_64-linux/lib/stubs"))
    search += sorted(glob.glob("/usr/local/cuda*/lib64/stubs"))
    search += ["/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu", "/usr/lib64"]
    # De-dup while preserving order.
    search = list(dict.fromkeys(d for d in search if d))

    def _prepend(d: str) -> None:
        os.environ["LIBRARY_PATH"] = d + ":" + os.environ.get("LIBRARY_PATH", "")

    for d in search:
        if _has(d, "libcuda.so"):
            _prepend(d)
            print(f"[libcuda] using libcuda.so from {d} (added to LIBRARY_PATH)")
            return

    for d in search:
        if _has(d, "libcuda.so.1"):
            link_dir = os.path.join(cache_root, "lib")
            os.makedirs(link_dir, exist_ok=True)
            link = os.path.join(link_dir, "libcuda.so")
            try:
                if not os.path.exists(link):
                    os.symlink(os.path.join(d, "libcuda.so.1"), link)
                _prepend(link_dir)
                print(f"[libcuda] symlinked {d}/libcuda.so.1 -> {link} (added to LIBRARY_PATH)")
            except OSError as e:
                print(f"[libcuda] WARN: could not create libcuda.so symlink: {e}")
            return

    print("[libcuda] WARN: no libcuda.so/.so.1 found; --compile may fail to link "
          "(-lcuda). Set LIBRARY_PATH to your CUDA driver/stubs dir manually.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Load the EXACT DiT config from a real checkpoint's config.json (recommended
    # for an apples-to-apples match with a deployed model). CLI flags below act
    # as defaults / overrides when --config-json is not given.
    p.add_argument("--config-json", type=str, default=None,
                   help="Path to a checkpoint config.json; reads diffusion_model_cfg "
                        "+ action_horizon + num_inference_timesteps for an exact match.")
    # Model size (defaults match the deployed DreamZero hand-pretrain config:
    # see checkpoints/*/checkpoint-*/config.json -> diffusion_model_cfg).
    p.add_argument("--dim", type=int, default=5120)
    p.add_argument("--ffn-dim", type=int, default=13824)
    p.add_argument("--num-heads", type=int, default=40)
    p.add_argument("--num-layers", type=int, default=40, help="Set smaller (e.g. 4) for a quick smoke test.")
    p.add_argument("--in-dim", type=int, default=36, help="16 latent ch + 20 i2v cond ch.")
    p.add_argument("--out-dim", type=int, default=16)
    # Chunking / action config (deployed defaults).
    p.add_argument("--num-frame-per-block", type=int, default=2)
    p.add_argument("--num-action-per-block", type=int, default=24)
    p.add_argument("--num-state-per-block", type=int, default=1)
    p.add_argument("--max-chunk-size", type=int, default=4)
    p.add_argument("--action-dim", type=int, default=48)
    p.add_argument("--max-state-dim", type=int, default=1)
    # Resolution (pixels). latent = px // 8; tokens/frame = (H//16) * (W//16).
    # 320x176 -> frame_seqlen=220, matching the training/serving bash scripts.
    p.add_argument("--height", type=int, default=176)
    p.add_argument("--width", type=int, default=320)
    # Rollout / diffusion.
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-inference-steps", type=int, default=8,
                   help="DiT denoise calls per AR block. Production serving uses NUM_DIT_STEPS "
                        "(default 8): the scheduler has 16 steps but only 8 actually call the DiT "
                        "(dit_step_mask), the rest reuse the previous flow prediction.")
    p.add_argument("--num-ar-steps", type=int, default=8,
                   help="Autoregressive BLOCKS to roll out (each block = num_frame_per_block frames).")
    # Optimisation toggles.
    p.add_argument("--triton-rope", action="store_true", help="Enable FlashDreams Triton RoPE kernel.")
    p.add_argument("--fp8", action="store_true",
                   help="FP8 quantization: swap the DiT nn.Linear layers for te.Linear and "
                        "run the denoise forward under transformer_engine fp8_autocast. Needs "
                        "Hopper/Ada + TransformerEngine. Attention stays bf16 (TE cuDNN); only "
                        "the GEMMs (q/k/v/o, ffn) go FP8 -- that's where the speedup is. "
                        "Recommended to first run WITHOUT --compile (FP8 + cudagraph is finicky).")
    p.add_argument("--fp8-recipe", type=str, default="current", choices=["current", "delayed"],
                   help="(te backend only) FP8 scaling recipe. 'current' (per-call amax) or "
                        "'delayed' (amax history). Default current.")
    p.add_argument("--fp8-mode", type=str, default="dynamic", choices=["dynamic", "weight_only"],
                   help="(torchao backend) 'dynamic': fp8 weight + dynamic fp8 activation "
                        "(real fp8-tensor-core GEMM; best when compute-bound / large M). "
                        "'weight_only': fp8 weight, bf16 activation (halves weight memory + "
                        "weight-load bandwidth, no activation-quant overhead; best for memory "
                        "savings and small-M / memory-bound cases like action_only).")
    p.add_argument("--fp8-backend", type=str, default="torchao", choices=["torchao", "te"],
                   help="FP8 implementation. 'torchao' (RECOMMENDED): torchao "
                        "Float8DynamicActivationFloat8WeightConfig on the block GEMMs, built on "
                        "torch._scaled_mm -- torch.compile-friendly (NO graph breaks), so FP8 GEMMs "
                        "live inside the SAME reduce-overhead cudagraph as bf16. Use with --compile. "
                        "'te': transformer_engine te.Linear (graph-breaks under compile; needs the "
                        "finicky manual --cudagraph path).")
    p.add_argument("--cudagraph", action="store_true",
                   help="Manually capture the STEADY-STATE denoise call into a CUDA graph "
                        "(torch.cuda.graph) and time replays. This is the only way FP8 (te.Linear) "
                        "gets the launch-overhead removed -- torch.compile can't cudagraph te.Linear. "
                        "Works for bf16 too (graphed-bf16 vs graphed-fp8 comparison). Implies no "
                        "torch.compile. Times steady-state only (cache capped).")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the DiT block forward EXACTLY like production "
                        "post_initialize (reduce-overhead, fullgraph=True, dynamic=False). "
                        "Eager by default; pass --compile to match real serving.")
    p.add_argument("--compile-mode", type=str, default="reduce-overhead",
                   help="torch.compile mode when --compile is set (production uses reduce-overhead).")
    # Production g1_sonic_server.py sets ATTENTION_BACKEND=TE (cuDNN via TransformerEngine).
    p.add_argument("--attention-backend", type=str, default="TE", choices=["FA2", "FA3", "TE", "torch"])
    p.add_argument("--num-cfg-passes", type=int, default=2, choices=[1, 2],
                   help="CFG forward passes per NORMAL denoise call. Single-GPU serving runs "
                        "cond+uncond sequentially (=2); 2-GPU serving splits them (=1). "
                        "Action-only mode always uses 1 (skip_cfg).")
    p.add_argument("--mode", type=str, default="both",
                   choices=["normal", "action_only", "both"],
                   help="Which inference mode(s) to benchmark. 'normal' = video+action "
                        "denoise (full DiT). 'action_only' = skip video generation, only "
                        "action/state tokens denoise against the cache (g1_sonic_client "
                        "--action-only). 'both' runs and reports each separately.")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    # Bench control.
    p.add_argument("--warmup", type=int, default=2, help="Warmup rollouts before timing.")
    p.add_argument("--repeat", type=int, default=3, help="Timed rollouts.")
    p.add_argument("--no-rope-check", action="store_true", help="Skip the RoPE numerical self-check.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _apply_config_json(args) -> None:
    """Override model/chunk args from a checkpoint config.json (in place)."""
    import json

    with open(args.config_json) as f:
        cfg = json.load(f)
    head = cfg.get("action_head_cfg", {}).get("config", cfg)
    dm = head["diffusion_model_cfg"]
    args.dim = dm["dim"]
    args.ffn_dim = dm["ffn_dim"]
    args.num_heads = dm["num_heads"]
    args.num_layers = dm["num_layers"]
    args.in_dim = dm["in_dim"]
    args.out_dim = dm["out_dim"]
    args.num_frame_per_block = dm["num_frame_per_block"]
    args.num_action_per_block = dm["num_action_per_block"]
    args.num_state_per_block = dm["num_state_per_block"]
    args.max_chunk_size = dm["max_chunk_size"]
    args.action_dim = dm["action_dim"]
    args.max_state_dim = dm["max_state_dim"]
    # NOTE: deliberately do NOT read num_inference_timesteps here. At inference the
    # action head hardcodes a 16-step scheduler and only runs the DiT on
    # NUM_DIT_STEPS (default 8) of them; config.json's value (often 4) is unused.
    print(f"[config] loaded DiT config from {args.config_json}")
    print(f"[config] frame_seqlen(in ckpt)={dm.get('frame_seqlen')} -> "
          f"set --height/--width so (H//16)*(W//16) matches it "
          f"(current {args.width}x{args.height} -> {(args.width // 16) * (args.height // 16)}).")


def _maybe_check_rope(device, dtype, args) -> None:
    """Assert the Triton RoPE matches the reference polar RoPE numerically."""
    import torch
    from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import (
        causal_rope_action_apply_polar,
        causal_rope_action_apply_triton,
    )
    from groot.vla.model.dreamzero.modules.wan2_1_submodule import rope_params

    torch.manual_seed(args.seed)
    head_dim = args.dim // args.num_heads
    n_video = (args.height // 16) * (args.width // 16) * args.num_frame_per_block
    nap, nsp = args.num_action_per_block, args.num_state_per_block
    arl = nap + nsp
    s_total = n_video + arl

    x = torch.randn(args.batch_size, s_total, args.num_heads, head_dim, device=device, dtype=dtype)
    # Video freqs: (S_video, 1, head_dim//2) complex, like CausalWanModel._create_freqs output.
    freqs = rope_params(4096, head_dim)[:n_video].view(n_video, 1, -1).to(device)
    freqs_action = rope_params(1024 * 10, head_dim).to(device)
    freqs_state = rope_params(1024, head_dim).to(device)

    ref = causal_rope_action_apply_polar(
        x.clone(), freqs, freqs_action, freqs_state, arl, nap, nsp, action_state_index=2,
    ).to(dtype)
    got = causal_rope_action_apply_triton(
        x.clone(), freqs, freqs_action, freqs_state, arl, nap, nsp, action_state_index=2,
    ).to(dtype)

    max_abs = (ref.float() - got.float()).abs().max().item()
    ok = torch.allclose(ref.float(), got.float(), atol=2e-2, rtol=2e-2)
    print(f"[rope-check] max_abs_diff={max_abs:.4e}  allclose={ok}")
    if not ok:
        raise SystemExit("[rope-check] FAILED: Triton RoPE does not match reference. Aborting.")


def _quantize_fp8_torchao(root, mode: str = "dynamic"):
    """FP8 the nn.Linear GEMMs in ``root`` via torchao. torch.compile-friendly
    (built on torch._scaled_mm, no graph breaks), so it runs inside the SAME
    reduce-overhead cudagraph as bf16.

    mode='dynamic': fp8 weight + dynamic fp8 activation (real fp8 GEMM; needs
        large-ish M to win). mode='weight_only': fp8 weight, bf16 activation
        (halves weight memory + weight-read bandwidth; no activation-quant
        overhead; better for memory + small-M / memory-bound action_only).
    Returns n_quantized.
    """
    import torch.nn as nn
    from torchao.quantization import (
        quantize_, Float8DynamicActivationFloat8WeightConfig, Float8WeightOnlyConfig,
    )

    # torch._scaled_mm needs both dims 16-aligned; the block GEMMs (dim=5120,
    # ffn=13824, q/k/v/o) all are, but filter defensively to skip any odd one.
    targets = [
        m for m in root.modules()
        if isinstance(m, nn.Linear) and m.in_features % 16 == 0 and m.out_features % 16 == 0
    ]

    def _filt(m, fqn):
        return isinstance(m, nn.Linear) and m.in_features % 16 == 0 and m.out_features % 16 == 0

    cfg = (Float8WeightOnlyConfig() if mode == "weight_only"
           else Float8DynamicActivationFloat8WeightConfig())
    quantize_(root, cfg, filter_fn=_filt)
    return len(targets)


def _swap_linear_to_te(root, dtype):
    """Replace nn.Linear inside ``root`` with FP8-padded te.Linear for FP8 GEMMs.

    Scope this to the transformer blocks (model.blocks) only -- the big GEMMs
    (q/k/v/o, ffn) -- and leave embeddings/head/norms in bf16 (tiny + irregular
    shapes). Only layers whose in/out features are both multiples of 16 are
    swapped; others stay nn.Linear. Weights are copied (bf16 no-op; FP8 quant
    happens at run time under fp8_autocast). Returns (n_swapped, n_skipped).
    """
    import torch
    import torch.nn.functional as F
    import transformer_engine.pytorch as te

    class _Fp8PaddedLinear(torch.nn.Module):
        """Wrap a te.Linear and zero-pad the row (token) dim to a multiple of 16.

        TE FP8 needs prod(shape[:-1]) % 8 == 0 and shape[-1] % 16 == 0. The DiT
        runs irregular sequence lengths (e.g. video 440 + action 24 + state 1 =
        465), so pad rows up, run the FP8 GEMM, then slice back. Linear is
        row-wise independent -> numerically exact (zero rows don't move amax).
        """

        def __init__(self, te_linear, multiple: int = 16):
            super().__init__()
            self.fc = te_linear
            self.multiple = multiple

        def forward(self, x):
            shape = x.shape
            x2 = x.reshape(-1, shape[-1])
            m = x2.shape[0]
            pad = (-m) % self.multiple
            if pad:
                x2 = F.pad(x2, (0, 0, 0, pad))
            out = self.fc(x2)
            if pad:
                out = out[:m]
            return out.reshape(*shape[:-1], out.shape[-1])

    n_swapped = n_skipped = 0

    def _recurse(module):
        nonlocal n_swapped, n_skipped
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.Linear):
                in_f, out_f = child.in_features, child.out_features
                if in_f % 16 or out_f % 16:
                    n_skipped += 1
                    continue
                has_bias = child.bias is not None
                new = te.Linear(in_f, out_f, bias=has_bias, params_dtype=dtype)
                with torch.no_grad():
                    new.weight.copy_(child.weight)
                    if has_bias:
                        new.bias.copy_(child.bias)
                new = new.to(device=child.weight.device)
                setattr(module, name, _Fp8PaddedLinear(new))
                n_swapped += 1
            else:
                _recurse(child)

    _recurse(root)
    return n_swapped, n_skipped


def _build_fp8_recipe(kind: str):
    """Build a TransformerEngine FP8 recipe (E4M3, forward-only inference)."""
    from transformer_engine.common import recipe

    if kind == "current" and hasattr(recipe, "Float8CurrentScaling"):
        return recipe.Float8CurrentScaling(fp8_format=recipe.Format.E4M3)
    # Fall back to delayed scaling (always available). Short amax history is
    # plenty for a steady inference workload.
    return recipe.DelayedScaling(
        fp8_format=recipe.Format.E4M3, amax_history_len=16, amax_compute_algo="max",
    )


def main() -> None:
    args = parse_args()
    # Manual CUDA-graph capture needs a capture-safe attention. TE's cuDNN fused attn
    # (and FA2/3) use a graph-unsafe RNG offset ("Offset increment outside graph capture
    # encountered unexpectedly"), so force the SDPA ("torch") backend for --cudagraph.
    # This does NOT affect the FP8 GEMM comparison: attention runs in bf16 either way;
    # FP8 lives in te.Linear (the GEMMs), which is independent of the attention backend.
    if args.cudagraph and args.attention_backend != "torch":
        print(f"  NOTE: --cudagraph -> forcing attention backend "
              f"{args.attention_backend} -> torch (SDPA) for capture safety.")
        args.attention_backend = "torch"
    # For TE attention OR te-backend FP8 (te.Linear), ensure NVIDIA libs are loadable
    # (re-execs once if needed). torchao FP8 doesn't need TE.
    _need_te = (args.fp8 and args.fp8_backend == "te")
    _ensure_nvidia_libs_loadable("TE" if _need_te else args.attention_backend)
    if args.config_json:
        _apply_config_json(args)

    # Make Triton / Inductor caches writable (some nodes have a read-only $HOME).
    cache_root = _setup_writable_caches()
    # torch.compile / Triton link against the CUDA driver; ensure -lcuda resolves
    # inside containers that only ship libcuda.so.1.
    if args.compile or args.triton_rope:
        _ensure_libcuda_linkable(cache_root)

    # Optimisation env flags must be set BEFORE importing the model module,
    # because they are read at import time.
    if args.triton_rope:
        os.environ["DREAMZERO_TRITON_ROPE"] = "True"
    os.environ["ATTENTION_BACKEND"] = args.attention_backend

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark (Triton/FlashAttention need a GPU).")

    device = torch.device("cuda")
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)

    from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import CausalWanModel

    print("=" * 78)
    print("DreamZero DiT inference-speed benchmark")
    print(f"  device={torch.cuda.get_device_name(0)}  dtype={args.dtype}")
    print(f"  triton_rope={args.triton_rope}  attention_backend={args.attention_backend}  "
          f"fp8={args.fp8}" + (f" ({args.fp8_backend}/{args.fp8_mode})" if args.fp8 else ""))
    if args.cudagraph:
        print("  exec=manual CUDA graph (steady-state capture, no torch.compile)")
    else:
        print(f"  compile={args.compile}" + (f" (mode={args.compile_mode})" if args.compile else " (eager)"))
    print(f"  triton_cache_dir={os.environ.get('TRITON_CACHE_DIR')}")
    print(f"  layers={args.num_layers} dim={args.dim} heads={args.num_heads}")
    print(f"  resolution={args.width}x{args.height} (px)  batch={args.batch_size}")
    print(f"  mode={args.mode}  dit_calls/block={args.num_inference_steps} (=NUM_DIT_STEPS)  "
          f"cfg_passes/call={args.num_cfg_passes}  num_ar_steps={args.num_ar_steps}")
    print("=" * 78)

    if args.triton_rope and not args.no_rope_check:
        _maybe_check_rope(device, dtype, args)

    # ----- Build the model (random init, no checkpoint, no HF download) -----
    # frame_seqlen drives the KV-cache cap (local_attn_size * frame_seqlen), so
    # derive it from the resolution to match the real run.
    frame_seqlen_cfg = (args.height // 16) * (args.width // 16)
    model = CausalWanModel(
        model_type="i2v",
        dim=args.dim,
        ffn_dim=args.ffn_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        in_dim=args.in_dim,
        out_dim=args.out_dim,
        frame_seqlen=frame_seqlen_cfg,
        max_chunk_size=args.max_chunk_size,
        num_frame_per_block=args.num_frame_per_block,
        num_action_per_block=args.num_action_per_block,
        num_state_per_block=args.num_state_per_block,
        action_dim=args.action_dim,
        max_state_dim=args.max_state_dim,
    )
    model = model.to(device=device, dtype=dtype).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params / 1e9:.2f} B")

    # ----- FP8 quantization (must run BEFORE compile) -----
    # Only the transformer blocks' GEMMs (q/k/v/o, ffn) go FP8 -- leave time/text
    # embeddings + head in bf16 (tiny + irregular shapes).
    fp8_recipe = None  # te-backend only; torchao bakes scaling into the weights.
    if args.fp8:
        cc = torch.cuda.get_device_capability(0)
        if cc < (8, 9):
            print(f"  WARNING: FP8 needs Hopper(9.0)/Ada(8.9)+; device cc={cc[0]}.{cc[1]} "
                  f"may not have FP8 tensor cores.")
        fp8_root = model.blocks if hasattr(model, "blocks") else model
        if args.fp8_backend == "torchao":
            try:
                import torchao  # noqa: F401
            except ImportError as e:
                raise SystemExit(f"--fp8-backend torchao requires torchao: pip install torchao ({e})")
            n_q = _quantize_fp8_torchao(fp8_root, args.fp8_mode)
            _desc = ("fp8 weight + bf16 act (weight-only: -50% weight mem/bw)"
                     if args.fp8_mode == "weight_only"
                     else "float8 dynamic act+weight (real fp8 GEMM)")
            print(f"  FP8 ENABLED (torchao, {args.fp8_mode}): {n_q} block nn.Linear -> {_desc}. "
                  f"compile-friendly, runs inside the normal --compile cudagraph.")
        else:  # te
            try:
                import transformer_engine.pytorch as te  # noqa: F401
            except (ImportError, OSError) as e:
                raise SystemExit(f"--fp8-backend te requires transformer_engine: {e}")
            n_sw, n_sk = _swap_linear_to_te(fp8_root, dtype)
            fp8_recipe = _build_fp8_recipe(args.fp8_recipe)
            print(f"  FP8 ENABLED (te): swapped {n_sw} nn.Linear -> te.Linear in model.blocks "
                  f"({n_sk} skipped, not 16-aligned); recipe={type(fp8_recipe).__name__} (E4M3)")
    if args.compile and args.cudagraph:
        print("  NOTE: --cudagraph given -> ignoring --compile (manual CUDA graph instead).")
        args.compile = False

    if args.compile:
        # Match production WANPolicyHead.post_initialize() exactly: compile
        # _forward_blocks with reduce-overhead + fullgraph + dynamic=False, and
        # the same high recompile limit (the KV cache grows each AR step, so
        # several shapes get compiled during warmup).
        #
        # FP8 caveat (te backend only): te.Linear.forward is wrapped in
        # torch.compiler.disable, so fullgraph=True hard-errors. We fall back to
        # fullgraph=False so dynamo graph-breaks at each te.Linear. torchao FP8 has
        # NO such break -> keep fullgraph=True (same as bf16), so the FP8 GEMMs are
        # inside the reduce-overhead cudagraph.
        fullgraph = not (args.fp8 and args.fp8_backend == "te")
        torch._dynamo.config.recompile_limit = 800
        model._forward_blocks = torch.compile(
            mode=args.compile_mode, fullgraph=fullgraph, dynamic=False,
        )(model._forward_blocks)
        # Production post_initialize() compiles BOTH the normal and action-only
        # block forwards; the action-only mode goes through this one.
        model._forward_action_only_blocks = torch.compile(
            mode=args.compile_mode, fullgraph=fullgraph, dynamic=False,
        )(model._forward_action_only_blocks)
        print(f"  torch.compile enabled on _forward_blocks + _forward_action_only_blocks "
              f"(mode={args.compile_mode}, fullgraph={fullgraph}, dynamic=False)")
        if args.fp8 and args.fp8_backend == "te":
            print("  NOTE: te-backend FP8 uses fullgraph=False (te.Linear can't be inlined), so "
                  "te.Linear stays outside the cudagraph. Prefer --fp8-backend torchao.")

    # ----- Derived shapes -----
    B = args.batch_size
    h_lat, w_lat = args.height // 8, args.width // 8
    frame_seqlen = (args.height // 16) * (args.width // 16)  # tokens per latent frame
    nfpb = args.num_frame_per_block
    head_dim = args.dim // args.num_heads
    nap, nsp = args.num_action_per_block, args.num_state_per_block
    action_horizon = nap  # streaming: one block of actions per AR block
    print(f"  frame_seqlen(tokens/frame)={frame_seqlen}  head_dim={head_dim}  "
          f"num_frame_per_block={nfpb}  block_seq_len={frame_seqlen * nfpb}")

    # The model caps the KV cache at local_attn_size frames (computed inside
    # CausalWanModel as max_chunk_size*nfpb+1). Once committed frames reach it,
    # every later step runs in the steady-state (capped/sliding) regime that
    # dominates a real episode. Make sure warmup reaches it, else that shape
    # would compile during timing and pollute the numbers (matches how
    # production warmup_compile fills the cache before serving).
    local_attn_frames = args.max_chunk_size * nfpb + 1 if args.max_chunk_size != -1 else -1
    # Effective cache cap in frames (model uses 21 when local_attn_size == -1).
    cap_frames = local_attn_frames if local_attn_frames != -1 else 21
    # First AR block index whose denoise runs against the FULL (capped) cache.
    # committed frames before block blk = 1 + nfpb*blk; capped when >= cap_frames.
    blocks_to_cap = max(-(-(cap_frames - 1) // nfpb), 0)  # ceil
    print(f"  KV-cache cap={cap_frames} frames ({cap_frames * frame_seqlen} tokens); "
          f"steady-state from block #{blocks_to_cap}")
    if args.num_ar_steps < blocks_to_cap + 1:
        print(f"  WARNING: --num-ar-steps={args.num_ar_steps} is too small to time the "
              f"capped/sliding regime (need >= {blocks_to_cap + 1}). Results will reflect "
              f"only the cache-filling phase, NOT steady-state serving speed.")

    def fake(*shape, dt=dtype):
        return torch.randn(*shape, device=device, dtype=dt)

    # Cached one-shot conditioning (these are produced once by CLIP/UMT5 in the
    # real pipeline; here just fake tensors with the right shape).
    context = fake(B, 512, 4096)
    clip_feature = fake(B, 257, 1280)

    def new_kv_cache():
        return [torch.zeros([2, B, 0, args.num_heads, head_dim], dtype=dtype, device=device)
                for _ in range(args.num_layers)]

    def video(n_frames):
        x = fake(B, args.out_dim, n_frames, h_lat, w_lat)
        y = fake(B, args.in_dim - args.out_dim, n_frames, h_lat, w_lat)
        return x, y

    def call(kv, x, y, timestep, start_frame, seq_len, action=None, ts_action=None,
             state=None, action_only=False):
        if fp8_recipe is not None:
            import transformer_engine.pytorch as te
            with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
                return model._forward_inference(
                    x=x, timestep=timestep, context=context, seq_len=seq_len,
                    kv_cache=kv, crossattn_cache=None, current_start_frame=start_frame,
                    y=y, clip_feature=clip_feature, action=action,
                    timestep_action=ts_action, state=state,
                    action_attend_to_noisy_video=(not action_only),
                    action_only=action_only,
                )
        return model._forward_inference(
            x=x, timestep=timestep, context=context, seq_len=seq_len,
            kv_cache=kv, crossattn_cache=None, current_start_frame=start_frame,
            y=y, clip_feature=clip_feature, action=action,
            timestep_action=ts_action, state=state,
            action_attend_to_noisy_video=(not action_only),
            action_only=action_only,
        )

    def commit(kv, updated):
        for i, u in enumerate(updated):
            kv[i] = u.clone()

    def rollout(timed: bool, action_only: bool):
        """One full AR rollout. Returns per-DiT-(denoise)-call latencies (ms) if timed.

        Mirrors WANPolicyHead.lazy_joint_video_action: an independent first frame
        (F=1) is conditioned into the cache, then each AR block denoises over
        ``num_inference_steps`` DiT calls, and a clean conditioning pass commits
        the block to the (rolling, capped) KV cache.

        action_only=False (normal): each denoise call is a full video+action DiT
        forward, run ``num_cfg_passes`` times for CFG.
        action_only=True: each denoise call only processes action/state tokens
        (``_forward_action_only_blocks``) attending to the cached clean frames; CFG
        is skipped (skip_cfg), so exactly 1 forward. The per-block conditioning
        commit is identical in both modes (real serving still encodes the observed
        frame into the cache).
        """
        kv = new_kv_cache()
        per_call: list[tuple[int, float]] = []  # (block_index, latency_ms)
        # action-only skips CFG (skip_cfg=True in production); normal runs CFG.
        n_passes = 1 if action_only else args.num_cfg_passes

        # Independent first frame: F=1, start_frame=0, no action -> commit (normal).
        x, y = video(1)
        ts = torch.zeros(B, 1, device=device, dtype=torch.int64)
        _, _, updated = call(kv, x, y, ts, start_frame=0, seq_len=frame_seqlen)
        commit(kv, updated)

        sf = 1
        block_seq_len = frame_seqlen * nfpb
        for blk in range(args.num_ar_steps):
            # Denoising loop for this block (cache holds previous frames), no commit.
            for s in range(args.num_inference_steps):
                t_val = 500 - s * 100
                xd, yd = video(nfpb)
                tsd = torch.full((B, nfpb), t_val, device=device, dtype=torch.int64)
                action = fake(B, action_horizon, args.action_dim)
                ts_action = torch.full((B, action_horizon), t_val, device=device, dtype=torch.int64)
                state = fake(B, nsp, args.max_state_dim)

                def _denoise():
                    for _ in range(n_passes):
                        call(kv, xd, yd, tsd, start_frame=sf, seq_len=block_seq_len,
                             action=action, ts_action=ts_action, state=state,
                             action_only=action_only)

                if timed:
                    torch.cuda.synchronize()
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    ev0.record()
                    _denoise()
                    ev1.record()
                    torch.cuda.synchronize()
                    per_call.append((blk, ev0.elapsed_time(ev1)))
                else:
                    _denoise()
            # Conditioning of the produced clean block -> commit (grows the cache).
            # Same full-video forward in both modes (observed frame -> cache).
            xc, yc = video(nfpb)
            tsc = torch.zeros(B, nfpb, device=device, dtype=torch.int64)
            _, _, updated = call(kv, xc, yc, tsc, start_frame=sf, seq_len=block_seq_len)
            commit(kv, updated)
            sf += nfpb
        return per_call

    def bench_mode(action_only: bool):
        """Warm up (compile/cache) then time one mode. Returns (tagged_calls, rollout_ms)."""
        label = "action_only" if action_only else "normal"
        print(f"\n[{label}] warmup x{args.warmup} (compile/cache, not timed)...")
        with torch.inference_mode():
            for _ in range(args.warmup):
                rollout(timed=False, action_only=action_only)
            torch.cuda.synchronize()
            print(f"[{label}] timing x{args.repeat}...")
            tagged: list[tuple[int, float]] = []
            roll_ms: list[float] = []
            for _ in range(args.repeat):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                calls = rollout(timed=True, action_only=action_only)
                torch.cuda.synchronize()
                roll_ms.append((time.perf_counter() - t0) * 1000)
                tagged.extend(calls)
        return tagged, roll_ms

    def fill_to_steady(action_only: bool):
        """Run the fill phase (commits only) until the KV cache is capped."""
        kv = new_kv_cache()
        bsl = frame_seqlen * nfpb
        x, y = video(1)
        ts = torch.zeros(B, 1, device=device, dtype=torch.int64)
        _, _, updated = call(kv, x, y, ts, start_frame=0, seq_len=frame_seqlen)
        commit(kv, updated)
        sf = 1
        for _ in range(blocks_to_cap + 1):
            xc, yc = video(nfpb)
            tsc = torch.zeros(B, nfpb, device=device, dtype=torch.int64)
            _, _, updated = call(kv, xc, yc, tsc, start_frame=sf, seq_len=bsl)
            commit(kv, updated)
            sf += nfpb
        return kv, sf

    def bench_cudagraph(action_only: bool):
        """Capture the steady-state denoise call into a CUDA graph and time replays.

        Returns a list of per-denoise-call latencies (ms). The denoise unit is the
        same as the normal path: n_passes forward(s) (CFG) for normal, 1 for
        action_only. Manual capture (not torch.compile) so te.Linear/FP8 is graphed
        too, removing the per-layer launch overhead.
        """
        label = "action_only" if action_only else "normal"
        n_passes = 1 if action_only else args.num_cfg_passes
        bsl = frame_seqlen * nfpb
        # Capture-safe attention: flash/mem-efficient SDPA allocate a workspace at capture
        # that gets reused/freed -> illegal access on replay (silent native crash). The
        # MATH backend is plain ops -> always replay-safe. Same backend for bf16 & fp8,
        # so the fp8-vs-bf16 delta still isolates the GEMM (te.Linear) effect.
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend

            def _math_sdpa():
                return sdpa_kernel([SDPBackend.MATH])
        except Exception:
            def _math_sdpa():
                return torch.backends.cuda.sdp_kernel(
                    enable_math=True, enable_flash=False, enable_mem_efficient=False)

        # NOTE: torch.no_grad (NOT inference_mode): inference-mode tensors interact badly
        # with CUDA graph capture/replay and can crash silently.
        with torch.no_grad():
            print(f"\n[{label}] filling KV cache to steady-state ({cap_frames} frames)...")
            kv, sf = fill_to_steady(action_only)

            # Static steady-state denoise inputs (fixed addresses for graph replay).
            xd, yd = video(nfpb)
            tsd = torch.full((B, nfpb), 300, device=device, dtype=torch.int64)
            action = fake(B, action_horizon, args.action_dim)
            ts_action = torch.full((B, action_horizon), 300, device=device, dtype=torch.int64)
            state = fake(B, nsp, args.max_state_dim)

            def _denoise():
                out = None
                for _ in range(n_passes):
                    out = call(kv, xd, yd, tsd, start_frame=sf, seq_len=bsl,
                               action=action, ts_action=ts_action, state=state,
                               action_only=action_only)
                return out

            # Warmup on a side stream (lets cuBLAS/cuDNN pick algos + FP8 amax settle
            # before capture; required for valid CUDA graph capture).
            print(f"[{label}] warmup x{max(args.warmup, 5)} (side stream, not timed)...")
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with _math_sdpa(), torch.cuda.stream(s):
                for _ in range(max(args.warmup, 5)):
                    _denoise()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            print(f"[{label}] capturing CUDA graph (math SDPA)...")
            g = torch.cuda.CUDAGraph()
            try:
                with _math_sdpa(), torch.cuda.graph(g):
                    # CRITICAL: keep the escaping output alive for the whole graph
                    # lifetime. If discarded, its graph-pool memory is freed and may be
                    # reused, so replay writes into freed memory -> flaky SIGSEGV.
                    static_out = _denoise()  # noqa: F841  (kept alive on purpose)
            except Exception as e:
                # A failed capture corrupts the CUDA context, so we cannot reliably keep
                # timing in this process. Report the root cause and bail out of this mode.
                print(f"[{label}] CUDA graph capture FAILED: {type(e).__name__}: {e}")
                print(f"[{label}] -> a non-capturable op remains in the captured region "
                      f"(CPU sync / host->device copy / graph-unsafe RNG). The CUDA context "
                      f"is now corrupt; aborting this run. Send me the error above so I can "
                      f"narrow the capture region.")
                return [], False

            # Probe one replay first so a replay-time crash surfaces as a Python error
            # (with a message) instead of a silent native abort mid-timing-loop.
            print(f"[{label}] probing 1 replay...")
            try:
                g.replay()
                torch.cuda.synchronize()
            except Exception as e:
                print(f"[{label}] CUDA graph REPLAY FAILED: {type(e).__name__}: {e}")
                print(f"[{label}] -> captured graph references unsafe memory on replay. "
                      f"Send me this error.")
                return [], False

            print(f"[{label}] timing x{args.repeat * args.num_inference_steps} graph replays...")
            lat = []
            for _ in range(args.repeat * args.num_inference_steps):
                torch.cuda.synchronize()
                ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                ev0.record(); g.replay(); ev1.record()
                torch.cuda.synchronize()
                lat.append(ev0.elapsed_time(ev1))
            return lat, True

    modes = (["normal", "action_only"] if args.mode == "both" else [args.mode])

    # ----- Run + report each selected mode -----
    calls_per_block = args.num_inference_steps

    # Reset the peak-memory high-water mark NOW, after build + (optional FP8)
    # quantize + compile. Otherwise `max_memory_allocated()` is pinned by the
    # one-time bf16 model construction (~33GB for 16.48B params), which hides the
    # true quantized inference footprint. From here on, peak = real inference
    # memory (weights + activations + KV cache), which is what matters for the
    # 32GB-5090 target.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"  [mem] reset peak stats after build/quant/compile; "
          f"currently allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB "
          f"(this ~= resident weights; peak below adds activations/KV)")

    if args.cudagraph:
        print("\n" + "=" * 78)
        print("RESULTS  (CUDA graph, steady-state only)")
        cg_results = {}
        for m in modes:
            cg_results[m] = bench_cudagraph(action_only=(m == "action_only"))
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        for m in modes:
            lat, graphed = cg_results[m]
            passes = 1 if m == "action_only" else args.num_cfg_passes
            if not lat:
                print("-" * 78)
                print(f"  [{m}]  CAPTURE FAILED (see error above)")
                continue
            call_ms = statistics.mean(lat)
            block_ms = call_ms * calls_per_block
            tag = "CUDA-graph replay" if graphed else "EAGER (capture failed)"
            print("-" * 78)
            print(f"  [{m}]  ({passes} forward(s)/denoise-call, {calls_per_block} calls/block)  [{tag}]")
            print(f"    per-denoise-call: mean={call_ms:.2f} ms  median={statistics.median(lat):.2f} ms  "
                  f"min={min(lat):.2f} ms")
            print(f"    per-AR-block (={calls_per_block} calls): {block_ms:.2f} ms  "
                  f"-> {1000.0 / block_ms:.1f} blocks/s")
        print("-" * 78)
        print(f"  peak GPU memory: {peak_mem:.2f} GB")
        print(f"  fp8={args.fp8}{f' ({args.fp8_recipe})' if args.fp8 else ''}  "
              f"steady-state cache={cap_frames} frames")
        print("  NOTE: steady-state denoise only, whole call captured in a CUDA graph.")
        print("=" * 78)
        return

    results = {}
    for m in modes:
        results[m] = bench_mode(action_only=(m == "action_only"))
    peak_mem = torch.cuda.max_memory_allocated() / 1e9

    print("\n" + "=" * 78)
    print("RESULTS")
    for m in modes:
        tagged, roll_ms = results[m]
        passes = 1 if m == "action_only" else args.num_cfg_passes
        all_ms = [ms for _, ms in tagged]
        steady_ms = [ms for blk, ms in tagged if blk >= blocks_to_cap]
        print("-" * 78)
        print(f"  [{m}]  ({passes} forward(s)/denoise-call, {calls_per_block} calls/block)")
        # Steady-state (capped cache) is what a long real episode runs at almost
        # always, so report it as the headline number.
        if steady_ms:
            s_call = statistics.mean(steady_ms)
            s_block = s_call * calls_per_block
            print(f"    STEADY-STATE (cache capped at {cap_frames} frames, block>=#{blocks_to_cap}):")
            print(f"      per-denoise-call: mean={s_call:.2f} ms  median={statistics.median(steady_ms):.2f} ms  "
                  f"min={min(steady_ms):.2f} ms")
            print(f"      per-AR-block (={calls_per_block} calls): {s_block:.2f} ms  "
                  f"-> {1000.0 / s_block:.1f} blocks/s")
        a_call = statistics.mean(all_ms)
        a_block = a_call * calls_per_block
        print(f"    ALL BLOCKS avg (fill+steady, cache 1..{cap_frames} frames):")
        print(f"      per-denoise-call: mean={a_call:.2f} ms  median={statistics.median(all_ms):.2f} ms  "
              f"min={min(all_ms):.2f} ms")
        print(f"      per-AR-block (={calls_per_block} calls): {a_block:.2f} ms  "
              f"-> {1000.0 / a_block:.1f} blocks/s")
        print(f"    full rollout ({args.num_ar_steps} blocks):  mean={statistics.mean(roll_ms):.1f} ms")
    print("-" * 78)
    print(f"  peak GPU memory: {peak_mem:.2f} GB")
    print("  NOTE: DiT denoise path only (no VAE/text/image encoders, no P2P).")
    print("        STEADY-STATE = real serving speed for a long episode (cache full).")
    print("        normal = full video+action DiT (with CFG); action_only skips")
    print("        video generation (only action/state tokens, skip_cfg).")
    print("        per-block = per-call x NUM_DIT_STEPS (default 8).")
    print("=" * 78)


if __name__ == "__main__":
    main()
