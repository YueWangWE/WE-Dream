#!/usr/bin/env python
"""End-to-end FULL-pipeline inference-timing benchmark for DreamZero (g1_sonic).

Unlike ``benchmark_inference_speed.py`` (which times the DiT denoise path only),
this script times the WHOLE real inference step, broken down by stage:

  * text / language encode   (UMT5 text encoder forward)
  * image encode             (CLIP + first-frame VAE conditioning, run once per
                              sequence at current_start_frame==0)
  * VAE encode               (observation frames -> latent, steady-state)
  * KV-cache fill            (conditioning passes that commit clean latents into
                              the KV cache, update_kv_cache=True)
  * DiT denoise              (the NUM_DIT_STEPS diffusion forwards, update_kv_cache=False)
  * other / scheduler        (everything else: noise gen, scheduler.step, ...)

It builds the REAL ``WANPolicyHead`` (exact same orchestration as
``g1_sonic_server.py``) but with RANDOM weights -- no checkpoint is loaded
(T5/CLIP/VAE/DiT weight loads are monkeypatched to no-ops). Stage *timing* is
weight-independent (it only depends on the architecture/shapes), so random
weights give faithful latencies while keeping startup fast and offline.

The real ``post_initialize`` (torch.compile of DiT + encoders + VAE) and the
real ``warmup_compile`` are run before timing, so the measured numbers match
post-warmup serving speed (compilation latency is NOT counted).

Config comes from a checkpoint ``config.json`` (``--config-json``); only the
config is read, never the weights. If omitted, the first ``checkpoints/**/
config.json`` is auto-discovered (its DiT sub-config matches the g1_sonic
deploy: dim=5120, 40 layers, frame_seqlen=220, num_frame_per_block=2).

Usage
-----
    python scripts/benchmark/benchmark_full_pipeline.py
    python scripts/benchmark/benchmark_full_pipeline.py \
        --config-json <g1_sonic ckpt>/config.json --modes both --steps 8
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time

# Reuse the env-setup helpers (writable caches, libcuda linking, NVIDIA libs for
# TransformerEngine) from the DiT-only benchmark in this same folder. These MUST
# run before importing torch / the model.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_inference_speed as bis  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-json", type=str, default=None,
                   help="Path to a checkpoint config.json (only the config is read, not weights). "
                        "If omitted, auto-discovers one under ./checkpoints.")
    p.add_argument("--height", type=int, default=176)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--modes", type=str, default="both", choices=["normal", "action_only", "both"])
    p.add_argument("--num-dit-steps", type=int, default=8,
                   help="Actual DiT forwards per denoise loop (NUM_DIT_STEPS). Matches deploy default 8.")
    p.add_argument("--attention-backend", type=str, default="TE", choices=["FA2", "FA3", "TE", "torch"])
    p.add_argument("--steps", type=int, default=8,
                   help="Number of timed inference steps per mode (after a fill step).")
    p.add_argument("--triton-rope", action="store_true", help="Enable FlashDreams Triton RoPE kernel.")
    p.add_argument("--no-compile", action="store_true",
                   help="Skip torch.compile (post_initialize). Faster startup, slower/inaccurate timing.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _discover_config_json(explicit: str | None) -> str:
    if explicit:
        if not os.path.isfile(explicit):
            raise SystemExit(f"--config-json not found: {explicit}")
        return explicit
    candidates = sorted(glob.glob(os.path.join("checkpoints", "**", "config.json"), recursive=True))
    # Prefer a g1_sonic config if present.
    g1 = [c for c in candidates if "g1_sonic" in c]
    pick = (g1 or candidates)
    if not pick:
        raise SystemExit(
            "No config.json found under ./checkpoints. Pass one with --config-json "
            "(only the config is read, no weights are loaded)."
        )
    return pick[0]


def _build_head_config(config_json: str):
    """Return a WANPolicyHeadConfig built from a checkpoint config.json, with all
    weight-loading disabled (random weights, fully offline)."""
    from groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf import (
        WANPolicyHeadConfig,
    )

    with open(config_json) as f:
        full = json.load(f)
    ahc = full["action_head_cfg"]["config"]

    # Strip top-level Hydra meta keys (we construct the config object directly);
    # sub-cfg dicts keep their _target_ for hydra.instantiate inside __init__.
    cfg = {k: v for k, v in ahc.items() if not k.startswith("_")}

    # Never touch checkpoints: skip DiT load and null out encoder weight paths.
    cfg["skip_component_loading"] = True
    for sub in ("diffusion_model_cfg", "text_encoder_cfg", "image_encoder_cfg", "vae_cfg"):
        s = cfg.get(sub)
        if isinstance(s, dict):
            for pk in ("diffusion_model_pretrained_path", "text_encoder_pretrained_path",
                       "image_encoder_pretrained_path", "vae_pretrained_path"):
                if pk in s:
                    s[pk] = None
    return WANPolicyHeadConfig(**cfg), cfg


def _construct_head_random_weights(head_cfg):
    """Construct the real WANPolicyHead but with random weights (no checkpoint IO)."""
    import torch
    from unittest import mock
    import groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf as ah_mod
    from groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf import WANPolicyHead

    # Patch the three weight-load paths used in WANPolicyHead.__init__:
    #   ensure_file(...) -> would download; torch.load(...) -> reads .pth;
    #   <module>.load_state_dict(...) -> copies weights.
    # With these no-op'd, components keep their random init. The DiT is skipped
    # via skip_component_loading=True.
    with mock.patch.object(ah_mod, "ensure_file", lambda *a, **k: "__noload__"), \
         mock.patch("torch.load", lambda *a, **k: {}), \
         mock.patch.object(torch.nn.Module, "load_state_dict", lambda self, *a, **k: ([], [])):
        head = WANPolicyHead(head_cfg)
    return head


class StageTimer:
    """Accumulates CUDA-event timings per pipeline stage across calls.

    Events are recorded asynchronously; elapsed times are read after a single
    final sync so measurement does not serialize the pipeline.
    """

    def __init__(self):
        import torch
        self._torch = torch
        self.events: dict[str, list] = {}
        self.enabled = False
        self._in_image = False  # guard so the first-frame VAE inside encode_image
        #                          is attributed to "image", not double-counted in "vae".

    def reset(self):
        self.events = {}

    def _record(self, stage: str, fn, *a, **k):
        if not self.enabled:
            return fn(*a, **k)
        s = self._torch.cuda.Event(enable_timing=True)
        e = self._torch.cuda.Event(enable_timing=True)
        s.record()
        out = fn(*a, **k)
        e.record()
        self.events.setdefault(stage, []).append((s, e))
        return out

    def install(self, head):
        """Monkeypatch the head's stage methods with timing wrappers."""
        orig_prompt = head.encode_prompt
        orig_image = head.encode_image
        orig_vae_encode = head.vae.encode
        orig_run = head._run_diffusion_steps

        def w_prompt(*a, **k):
            return self._record("text", orig_prompt, *a, **k)

        def w_image(*a, **k):
            if not self.enabled:
                return orig_image(*a, **k)
            self._in_image = True
            try:
                return self._record("image", orig_image, *a, **k)
            finally:
                self._in_image = False

        def w_vae(*a, **k):
            # Skip when called from inside encode_image (first-frame conditioning);
            # that time is already counted under "image".
            if self._in_image:
                return orig_vae_encode(*a, **k)
            return self._record("vae", orig_vae_encode, *a, **k)

        def w_run(*a, **k):
            meta = k.get("kv_cache_metadata") or {}
            stage = "kv_fill" if meta.get("update_kv_cache") else "denoise"
            return self._record(stage, orig_run, *a, **k)

        head.encode_prompt = w_prompt
        head.encode_image = w_image
        head.vae.encode = w_vae
        head._run_diffusion_steps = w_run

    def totals_ms(self) -> dict[str, float]:
        self._torch.cuda.synchronize()
        out = {}
        for stage, pairs in self.events.items():
            out[stage] = sum(s.elapsed_time(e) for s, e in pairs)
        return out


def _make_batch(B, num_video_frames, height, width, max_state_dim, device, torch):
    from transformers.feature_extraction_utils import BatchFeature
    dummy_text = torch.ones(B, 512, device=device, dtype=torch.long)
    dummy_mask = torch.ones(B, 512, device=device, dtype=torch.long)
    return BatchFeature(data={
        "images": torch.randint(0, 256, (B, num_video_frames, height, width, 3),
                                device=device, dtype=torch.uint8),
        "text": dummy_text,
        "text_attention_mask": dummy_mask,
        "text_negative": dummy_text,
        "text_attention_mask_negative": dummy_mask,
        "state": torch.zeros(B, 1, max_state_dim, device=device, dtype=torch.bfloat16),
        "embodiment_id": torch.zeros(B, device=device, dtype=torch.long),
    })


def _reset_head_state(head):
    head.current_start_frame = 0
    head.language = None
    head.clip_feas = None
    head.ys = None
    head.kv_cache1 = None
    head.kv_cache_neg = None
    head.crossattn_cache = None
    head.crossattn_cache_neg = None
    head._history_buffer = []


def main() -> None:
    args = parse_args()

    # --- env setup (must precede torch / model import) ---
    bis._ensure_nvidia_libs_loadable(args.attention_backend)  # may re-exec once
    cache_root = bis._setup_writable_caches()
    if not args.no_compile:
        bis._ensure_libcuda_linkable(cache_root)
    os.environ["ATTENTION_BACKEND"] = args.attention_backend
    os.environ["NUM_DIT_STEPS"] = str(args.num_dit_steps)
    if args.triton_rope:
        os.environ["DREAMZERO_TRITON_ROPE"] = "True"

    import torch
    from transformers.feature_extraction_utils import BatchFeature

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark.")
    torch._dynamo.config.recompile_limit = 800
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    config_json = _discover_config_json(args.config_json)

    print("=" * 78)
    print("DreamZero FULL-pipeline inference-timing benchmark")
    print(f"  device={torch.cuda.get_device_name(0)}  dtype=bfloat16")
    print(f"  attention_backend={args.attention_backend}  triton_rope={args.triton_rope}")
    print(f"  compile={not args.no_compile} (mode=reduce-overhead)")
    print(f"  resolution={args.width}x{args.height} (px)  modes={args.modes}")
    print(f"  NUM_DIT_STEPS={args.num_dit_steps}  timed_steps/mode={args.steps}")
    print(f"  config_json={config_json}")
    print("  weights: RANDOM (no checkpoint loaded)")
    print("=" * 78)

    head_cfg, raw_cfg = _build_head_config(config_json)
    head = _construct_head_random_weights(head_cfg)
    head.eval()

    n_params = sum(p.numel() for p in head.parameters())
    print(f"  total pipeline params: {n_params / 1e9:.2f} B (DiT+T5+CLIP+VAE, random)")

    # Move the whole pipeline to GPU in bf16 in one pass (NEVER fp32 on GPU, which
    # would need ~2x memory and OOM). post_initialize() then just compiles.
    head.to(device=device, dtype=torch.bfloat16)
    max_state_dim = head.model.max_state_dim

    if not args.no_compile:
        head.post_initialize()

    timer = StageTimer()
    timer.install(head)

    # --- real warmup (compiles every shape; not timed) ---
    print("\n[warmup] running real warmup_compile('both') (compile/cache, not timed)...")
    timer.enabled = False
    head.warmup_compile(height=args.height, width=args.width, warmup_modes="both")

    mode_list = (["normal", "action_only"] if args.modes == "both" else [args.modes])
    stage_order = ["text", "image", "vae", "kv_fill", "denoise", "other"]

    results: dict[str, dict] = {}
    for mode in mode_list:
        action_only = (mode == "action_only")
        attend_video = not action_only
        print(f"\n[{mode}] timing {args.steps} steps...")
        _reset_head_state(head)

        # One untimed first call (frames=1) to set up clip/ys/KV (current_start_frame 0 -> 1).
        # NOTE: must use inference_mode (not no_grad) to match warmup_compile's
        # @torch.inference_mode(): the warmup records cudagraphs and creates "inference
        # tensors" (KV cache etc.); inplace-updating them under plain no_grad raises
        # "Inplace update to inference tensor outside InferenceMode is not allowed."
        timer.enabled = False
        with torch.inference_mode():
            head.lazy_joint_video_action(
                backbone_output=BatchFeature(data={}),
                action_input=_make_batch(1, 1, args.height, args.width, max_state_dim, device, torch),
                action_only_inference=action_only,
                action_attend_to_noisy_video=attend_video,
            )

        # Timed steady-state steps (frames=4). The head's internal sliding-window
        # reset cycles cache size like real serving; averaging over `steps` calls
        # gives the typical per-step cost.
        timer.reset()
        timer.enabled = True
        call_walls = []
        for _ in range(args.steps):
            t0 = time.perf_counter()
            with torch.inference_mode():
                head.lazy_joint_video_action(
                    backbone_output=BatchFeature(data={}),
                    action_input=_make_batch(1, 4, args.height, args.width, max_state_dim, device, torch),
                    action_only_inference=action_only,
                    action_attend_to_noisy_video=attend_video,
                )
            # lazy_joint_video_action syncs internally at the end, so wall time is accurate.
            call_walls.append((time.perf_counter() - t0) * 1000.0)
        timer.enabled = False

        totals = timer.totals_ms()
        n = args.steps
        per_step = {s: totals.get(s, 0.0) / n for s in stage_order if s != "other"}
        mean_wall = statistics.mean(call_walls)
        accounted = sum(per_step.values())
        per_step["other"] = max(mean_wall - accounted, 0.0)
        results[mode] = {"per_step": per_step, "wall": mean_wall, "walls": call_walls}

    # --- report ---
    print("\n" + "=" * 78)
    print("RESULTS  (per inference step, averaged; ms)")
    print("-" * 78)
    labels = {
        "text": "text/T5 encode", "image": "image encode (CLIP+1st-frame VAE)",
        "vae": "VAE encode (obs->latent)", "kv_fill": "KV-cache fill (conditioning)",
        "denoise": f"DiT denoise ({args.num_dit_steps} forwards)", "other": "other (noise/scheduler/misc)",
    }
    for mode in mode_list:
        r = results[mode]
        print(f"\n  [{mode}]  per-step wall: mean={r['wall']:.1f} ms  "
              f"({1000.0 / r['wall']:.1f} steps/s)")
        for s in stage_order:
            v = r["per_step"].get(s, 0.0)
            pct = (v / r["wall"] * 100.0) if r["wall"] > 0 else 0.0
            print(f"      {labels[s]:<38} {v:8.2f} ms  ({pct:4.1f}%)")
    print("-" * 78)
    print(f"  peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("  NOTE: full real pipeline (T5/CLIP/VAE/KV-fill/DiT) with RANDOM weights.")
    print("        image-encode runs only on the first frame of a sequence; in")
    print("        steady state it's ~0 and VAE-encode carries the obs cost.")
    print("        'other' = noise gen + scheduler.step + python overhead.")
    print("=" * 78)


if __name__ == "__main__":
    main()
