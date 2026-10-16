#!/usr/bin/env python3
"""Encode one adjacent RGB frame pair with the bundled LAM; no dataset pipeline."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys


def preprocess_image(path):
    import cv2
    import numpy as np
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if w / h > 4 / 3:
        crop_w = int(round(h * 4 / 3)); x = (w - crop_w) // 2
        rgb = rgb[:, x:x + crop_w]
    elif w / h < 4 / 3:
        crop_h = int(round(w * 3 / 4)); y = (h - crop_h) // 2
        rgb = rgb[y:y + crop_h]
    return cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0


def load_lam(checkpoint, device):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external/lam_project"))
    from lam.modules import LatentActionModel
    # The official Lightning checkpoint contains hyperparameters and a lam.* state_dict.
    # This loads the identical core module without requiring the Lightning training wrapper.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hp = saved.get("hyper_parameters", {})
    model = LatentActionModel(
        in_dim=hp.get("image_channels", 3), model_dim=hp.get("lam_model_dim", 512),
        latent_dim=hp.get("lam_latent_dim", 32), patch_size=hp.get("lam_patch_size", 16),
        enc_blocks=hp.get("lam_enc_blocks", 8), dec_blocks=hp.get("lam_dec_blocks", 8),
        num_heads=hp.get("lam_num_heads", 8), dropout=hp.get("lam_dropout", 0.0),
    )
    weights = {k.removeprefix("lam."): v for k, v in saved["state_dict"].items() if k.startswith("lam.")}
    model.load_state_dict(weights, strict=True)
    return model.eval().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame0", type=Path, required=True)
    parser.add_argument("--frame1", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/LAM_400k.ckpt"))
    parser.add_argument("--output", type=Path, default=Path("data/sample/latent_action.npy"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import numpy as np
    import torch
    model = load_lam(args.checkpoint, args.device)
    pair = np.stack([preprocess_image(args.frame0), preprocess_image(args.frame1)])[None]
    with torch.inference_mode():
        latent = model.encode(torch.from_numpy(pair).to(args.device))["z_rep"]
    latent = latent.float().cpu().numpy().reshape(-1)
    if latent.shape != (32,):
        raise ValueError(f"Expected the 32-D LAM checkpoint, got {latent.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, latent)
    print(f"Saved {latent.shape} latent action to {args.output}")


if __name__ == "__main__":
    main()
