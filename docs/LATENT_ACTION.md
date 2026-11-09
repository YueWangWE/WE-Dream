# Latent-action extraction

Use the frozen latent-action model (LAM) to extract a 32-D action representation from two consecutive frames. The supplied latent-action datasets already contain these labels, so this step is only needed when preparing new videos.

The model is under `external/lam_project/lam/modules/`. Download `LAM_400k.ckpt` to `checkpoints/` using the [LAM entry in the model download guide](CHECKPOINTS.md#base-model-files).

```bash
python examples/extract_latent_pair.py \
  --frame0 data/sample/frame_000000.png \
  --frame1 data/sample/frame_000001.png \
  --checkpoint checkpoints/LAM_400k.ckpt \
  --output data/sample/latent_action.npy
```

> Use two consecutive frames on the 30 Hz timebase. Each image is converted to RGB, centre-cropped to 4:3, resized to **320×240** with bilinear interpolation, converted to float32 and divided by 255. Input shape is `[B,2,240,320,3]`. This resolution belongs to LAM, not the WE-Dream training video transform.

The example loads the architecture and weights from the checkpoint and runs `encode()` in evaluation mode. It saves a **32-D float32 `z_rep`** vector (the deterministic posterior mean) as a NumPy `.npy` file.

> **Alignment:** pair `(t,t+1)` produces label `t`; N frames yield N−1 labels. Use consecutive 30 Hz frames, never cross episode boundaries, and keep frame/label indices aligned.
