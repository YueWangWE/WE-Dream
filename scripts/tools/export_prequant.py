"""Export a prequantized (fp8/int8/int4) snapshot of a WE-Dream checkpoint.

Replays the server's load and quantize pipeline (GrootSimPolicy.__init__):
VLA.from_pretrained, the optional eval_bf16 cast, then torchao streaming
quantization of the DiT (and optionally T5 / token_embedding). The complete
quantized state_dict is saved to one .pt. Peak host memory equals a normal
quantized server start.

Serving loads it with ``--prequant <file>``. Export in the same environment
used for serving; the torchao subclass layout must match.

Usage:
    PYTHONPATH=. python scripts/tools/export_prequant.py \
        --model-path checkpoints/we-dream-g1-latent-2kh \
        --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding
"""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf

from groot.vla.utils.config_compat import normalize_model_targets


def resolve_model_class(model_dir: Path):
    """Same _target_ resolution as GrootSimPolicy.__init__."""
    train_cfg = OmegaConf.create(normalize_model_targets(
        OmegaConf.to_container(OmegaConf.load(model_dir / "experiment_cfg" / "conf.yaml"), resolve=False)
    ))
    target = train_cfg.model._target_
    for suffix in (".from_pretrained", ".from_pretrained_for_tuning",
                   ".from_pretrained_with_wrapped_action_head"):
        if target.endswith(suffix):
            target = target.rsplit(".", 1)[0]
            break
    cls_module, cls_name = target.rsplit(".", 1)
    if "lora" in cls_name:
        cls_module, cls_name = cls_module.rsplit(".", 1)
    return getattr(importlib.import_module(cls_module), cls_name), train_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--fp8-mode", default="dynamic",
                        choices=["dynamic", "weight_only", "int8_dynamic",
                                 "int8_weight_only", "int4_weight_only"])
    parser.add_argument("--fp8-text-encoder", action="store_true")
    parser.add_argument("--fp8-token-embedding", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=None,
                        help="Output .pt (default: <model-path>/prequant/prequant_<mode>.pt)")
    args = parser.parse_args()

    model_dir = Path(args.model_path)
    out_path = Path(args.output) if args.output else (
        model_dir / "prequant" / f"prequant_{args.fp8_mode}.pt"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_cls, train_cfg = resolve_model_class(model_dir)
    print(f"[export] model class: {model_cls.__module__}.{model_cls.__name__}")

    model = model_cls.from_pretrained(str(model_dir))
    model.eval()
    model.requires_grad_(False)

    eval_bf16 = bool(train_cfg.get("eval_bf16", False))
    if eval_bf16:
        print("[export] eval_bf16=True -> casting to bfloat16")
        model = model.to(dtype=torch.bfloat16)

    # Same order as GrootSimPolicy.__init__.
    from groot.vla.model.we_dream.modules.fp8_quantization import (
        quantize_dit_streaming,
        quantize_embedding_int8,
    )
    padding_idx = getattr(model.action_head.text_encoder.token_embedding, "padding_idx", None)
    print(f"[export] quantizing DiT (mode={args.fp8_mode}) on {args.device} ...")
    quantize_dit_streaming(model.action_head.model, device=args.device,
                           mode=args.fp8_mode, label="DiT")
    if args.fp8_token_embedding:
        quantize_embedding_int8(model.action_head.text_encoder,
                                attr="token_embedding", label="T5")
    if args.fp8_text_encoder:
        print(f"[export] quantizing T5 (weight_only) on {args.device} ...")
        quantize_dit_streaming(model.action_head.text_encoder,
                               device=args.device, mode="weight_only", label="T5")

    # torch.save keeps the torchao tensor subclasses (safetensors cannot).
    print("[export] moving state_dict to CPU ...")
    state_dict = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}

    manifest = {
        "fp8_mode": args.fp8_mode,
        "fp8_text_encoder": args.fp8_text_encoder,
        "fp8_token_embedding": args.fp8_token_embedding,
        "eval_bf16": eval_bf16,
        "token_embedding_padding_idx": padding_idx,
        "source_checkpoint": str(model_dir.resolve()),
        "torch_version": torch.__version__,
        "torchao_version": importlib.import_module("torchao").__version__,
    }
    print(f"[export] manifest: {manifest}")
    print(f"[export] saving to {out_path} ...")
    torch.save({"state_dict": state_dict, "manifest": manifest}, out_path)
    print(f"[export] done: {out_path} ({os.path.getsize(out_path) / 1e9:.1f} GB)")
    print(f"[export] serve with:  --prequant {out_path}")


if __name__ == "__main__":
    main()
