"""Resolve local inference assets without changing saved checkpoint metadata."""
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


_WAN_FILES = {
    "text_encoder_pretrained_path": "models_t5_umt5-xxl-enc-bf16.pth",
    "image_encoder_pretrained_path": "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
    "vae_pretrained_path": "Wan2.1_VAE.pth",
}
_WAN_DIRECTORIES = {"dit_version", "diffusion_model_pretrained_path"}


def resolve_inference_paths(config, *, environ=None, require_wan_files=True):
    """Return a config copy with explicit asset-directory overrides applied.

    Only the public UMT5 identifier gets an automatic local default. Custom
    paths/identifiers remain intact unless their environment override is set.
    Explicit local paths fail early instead of falling back to a Hub download.
    Prequantized models and transform-only configs do not read Wan weight files;
    those callers set ``require_wan_files=False``.
    """
    environ = os.environ if environ is None else environ
    directories = {}
    for name in ("WAN_CKPT_DIR", "TOKENIZER_DIR"):
        if environ.get(name):
            path = Path(environ[name]).expanduser()
            if not path.is_dir():
                raise FileNotFoundError(f"{name} must name an existing local directory: {path}")
            directories[name] = path

    wan_dir = directories.get("WAN_CKPT_DIR")
    tokenizer_dir = directories.get("TOKENIZER_DIR")
    default_tokenizer = Path("checkpoints/umt5-xxl")

    def resolve(value):
        if isinstance(value, Mapping):
            result = {}
            for key, item in value.items():
                if wan_dir is not None and key in _WAN_FILES:
                    path = wan_dir / _WAN_FILES[key]
                    if require_wan_files and not path.is_file():
                        raise FileNotFoundError(f"WAN_CKPT_DIR is missing a required component: {path}")
                    result[key] = str(path)
                elif wan_dir is not None and key in _WAN_DIRECTORIES:
                    result[key] = str(wan_dir)
                elif key == "tokenizer_path" and tokenizer_dir is not None:
                    result[key] = str(tokenizer_dir)
                elif key == "tokenizer_path" and item == "google/umt5-xxl" and default_tokenizer.is_dir():
                    result[key] = str(default_tokenizer)
                else:
                    result[key] = resolve(item)
            return result
        if isinstance(value, (list, tuple)):
            return [resolve(item) for item in value]
        return value

    return resolve(config)
