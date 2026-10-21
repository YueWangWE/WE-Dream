# Model downloads and checkpoint conversion

## Base model files

Download the **Wan2.1 model** files and **UMT5-XXL** tokenizer to the paths below. Run commands from the repository root.

> **LAM** is optional and only needed for the extraction example.

| Component | Download | Local destination |
| --- | --- | --- |
| Wan2.1 I2V-14B-480P | [Model files](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/main) | `checkpoints/Wan2.1-I2V-14B-480P/` |
| UMT5-XXL tokenizer | [Tokenizer files](https://huggingface.co/google/umt5-xxl/tree/main) | `checkpoints/umt5-xxl/` |
| DreamDojo LAM (optional extraction sample) | [LAM_400k.ckpt](https://huggingface.co/nvidia/DreamDojo/blob/main/LAM_400k.ckpt) · [direct download](https://huggingface.co/nvidia/DreamDojo/resolve/main/LAM_400k.ckpt) | `checkpoints/LAM_400k.ckpt` |

```bash
# Wan model components.
hf download Wan-AI/Wan2.1-I2V-14B-480P \
  --local-dir checkpoints/Wan2.1-I2V-14B-480P

# Tokenizer files only.
hf download google/umt5-xxl \
  config.json special_tokens_map.json spiece.model tokenizer.json tokenizer_config.json \
  --local-dir checkpoints/umt5-xxl

# Optional: only needed to run the LAM extraction example.
hf download nvidia/DreamDojo LAM_400k.ckpt --local-dir checkpoints
```

Required layout:

```text
checkpoints/
  Wan2.1-I2V-14B-480P/
    diffusion_pytorch_model-*.safetensors  # all seven shards
    diffusion_pytorch_model.safetensors.index.json
    models_t5_umt5-xxl-enc-bf16.pth
    models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
    Wan2.1_VAE.pth
  umt5-xxl/                              # the five tokenizer files above
  LAM_400k.ckpt                          # optional
```

`WAN_CKPT_DIR` and `TOKENIZER_DIR` override these default directories.

## WE-Dream pretrained models

> All four models are saved at **step 50,000** and provided as safetensors, ready for finetuning. `2kh`, `5kh` and `10kh` mean 2,000, 5,000 and 10,000 hours of pretraining data. The `2kh` setup uses EgoDex and EgoVerse; the larger latent-action models additionally use EgoWE, whose data is not distributed.

| Pretraining target | Human-video scale | Download | Local destination |
|---|---|---|---|
| Hand action | `2kh` (2,000 hours) | [ModelScope](https://modelscope.ai/models/Boqian_Li/we-dream-hand-2kh) | `checkpoints/we-dream-hand-2kh/` |
| Latent action | `2kh` (2,000 hours) | [ModelScope](https://modelscope.ai/models/Boqian_Li/we-dream-latent-2kh) | `checkpoints/we-dream-latent-2kh/` |
| Latent action | `5kh` (5,000 hours) | [ModelScope](https://modelscope.ai/models/Boqian_Li/we-dream-latent-5kh) | `checkpoints/we-dream-latent-5kh/` |
| Latent action | `10kh` (10,000 hours) | [ModelScope](https://modelscope.ai/models/Boqian_Li/we-dream-latent-10kh) | `checkpoints/we-dream-latent-10kh/` |

### Download

Sign in to **ModelScope.ai** and request access from the model links above; requests are approved automatically. Use a token from the same account ([access tokens](https://modelscope.ai/my/myaccesstoken)).

```bash
python -m pip install modelscope-hub==0.4.6
read -rsp "ModelScope.ai token: " MODELSCOPE_API_TOKEN
export MODELSCOPE_API_TOKEN

# Download all four models
python scripts/tools/download_pretrained_checkpoint.py all

# Download one model
python scripts/tools/download_pretrained_checkpoint.py <checkpoint>
```

Replace `<checkpoint>` with `we-dream-hand-2kh`, `we-dream-latent-2kh`, `we-dream-latent-5kh`, or `we-dream-latent-10kh`.

> Downloads verify SHA256 and all referenced weight shards. Rerun the command to resume.

> **Download options:** `MAX_WORKERS=128` (override with `--workers`); `--checkpoint-root=checkpoints`.
>
> **Storage:** about **46 GB** for `2kh` latent, **92 GB** each for the others, preserving their exported precision.

Select one model as `PRETRAINED_MODEL_PATH` for [G1 finetuning](G1_FINETUNE.md#finetune) or for a [new embodiment](NEW_EMBODIMENT.md).

## G1 finetuned models

These G1-finetuned checkpoints use the neck-enabled 45-D state / 80-D action interface. Set `MODEL_PATH` for [open-loop replay or deployment](DEPLOYMENT.md). Links are pending.

| Pretraining initialization | Download | Local destination |
|---|---|---|
| Hand action, `2kh` (2,000 hours) | **TODO: checkpoint link** | `checkpoints/we-dream-g1-hand-2kh/` |
| Latent action, `2kh` (2,000 hours) | **TODO: checkpoint link** | `checkpoints/we-dream-g1-latent-2kh/` |
| Latent action, `5kh` (5,000 hours) | **TODO: checkpoint link** | `checkpoints/we-dream-g1-latent-5kh/` |
| Latent action, `10kh` (10,000 hours) | **TODO: checkpoint link** | `checkpoints/we-dream-g1-latent-10kh/` |

## Checkpoint package format

Released WE-Dream checkpoints use safetensors and load directly; checkpoints from FSDP2 pretraining use DCP (`model_dcp/`) by default and need the export step below.

## Export FSDP2 checkpoints for finetuning

For checkpoints from your own FSDP2 training run, export `model_dcp/` to safetensors for finetuning or deployment. Run these commands in the training environment on a host with sufficient CPU RAM and disk space:

```bash
python scripts/tools/export_fsdp2_dcp_to_hf.py \
  --checkpoint-dir checkpoints/we-dream-hand/checkpoint-50000 --dtype keep
python scripts/tools/verify_exported_hf_ckpt.py \
  checkpoints/we-dream-hand/checkpoint-50000 --against-dcp
```

> `--dtype keep` preserves the saved dtype for exact verification. Use `--dtype bf16` for smaller files, and omit `--against-dcp` when checking that export. Export is in place by default; set `--output-dir` to write elsewhere.

## ZeRO-3 to FSDP2 resume

FSDP2 is our default. Tried ZeRO-3 and found multi-node training too slow? Here is the undo button: convert the checkpoint with its optimizer and scheduler state, then continue with FSDP2.

```bash
python scripts/tools/convert_deepspeed_ckpt_for_fsdp2.py \
  --ds-ckpt-dir checkpoints/we-dream-zero3/checkpoint-2000 \
  --output-dir checkpoints/we-dream-fsdp2/checkpoint-2000 \
  --weights fp32
```

This reconstructs FP32 weights and Adam moments, and copies scheduler/trainer state and experiment metadata for FSDP2 continuation.
