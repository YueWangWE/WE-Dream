# Models

Browse all released models in the [Hugging Face collection](https://huggingface.co/collections/we-dream/we-dream-models-6aefa87e77183066b341aabe). They are provided as safetensors and can be loaded directly.

## Download

Sign in to Hugging Face and accept the access terms on the model page. Requests are approved automatically. Authenticate the [HF CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) with the same account:

```bash
hf auth login

# G1 model for inference.
hf download we-dream/posttrain-g1-latent-10kh \
  --local-dir checkpoints/we-dream-g1-latent-10kh

# Example: a pretrained model for post-training.
hf download we-dream/pretrain-latent-10kh \
  --local-dir checkpoints/we-dream-latent-10kh
```

For another model, use its repository and local destination from the tables below. Rerun the same command to resume an interrupted download. If `hf` is unavailable, install the CLI following the [installation guide](https://huggingface.co/docs/huggingface_hub/guides/cli#standalone-installer-recommended).

## WE-Dream pretrained models

All five models were pretrained for **50,000 steps**. `2kh`, `5kh` and `10kh` refer to the human-video data scale, not training steps. The 2kh models use EgoDex and EgoVerse; the larger latent-action models also use EgoWE, which is not included in the public data release.

| Pretraining | Video scale | Hugging Face repository | Local destination |
| --- | --- | --- | --- |
| Action-free | 2,000 hours | [we-dream/pretrain-action-free-2kh](https://huggingface.co/we-dream/pretrain-action-free-2kh) | `checkpoints/we-dream-action-free-2kh/` |
| Hand action | 2,000 hours | [we-dream/pretrain-hand-2kh](https://huggingface.co/we-dream/pretrain-hand-2kh) | `checkpoints/we-dream-hand-2kh/` |
| Latent action | 2,000 hours | [we-dream/pretrain-latent-2kh](https://huggingface.co/we-dream/pretrain-latent-2kh) | `checkpoints/we-dream-latent-2kh/` |
| Latent action | 5,000 hours | [we-dream/pretrain-latent-5kh](https://huggingface.co/we-dream/pretrain-latent-5kh) | `checkpoints/we-dream-latent-5kh/` |
| Latent action | 10,000 hours | [we-dream/pretrain-latent-10kh](https://huggingface.co/we-dream/pretrain-latent-10kh) | `checkpoints/we-dream-latent-10kh/` |

Set `PRETRAINED_MODEL_PATH` to the downloaded directory for [G1 post-training](G1_FINETUNE.md#finetune). Each model includes its configuration and experiment metadata. The latent 2kh export is about 46 GB; the other pretraining exports are about 92 GB each, preserving their saved precision.

## G1 finetuned models

The released G1 model uses a **45-D state / 80-D action** interface, including neck control. Set `MODEL_PATH` to the downloaded directory for [inference](DEPLOYMENT.md).

| Pretraining initialization | Hugging Face repository | Local destination |
| --- | --- | --- |
| Latent action, 10,000 hours | [we-dream/posttrain-g1-latent-10kh](https://huggingface.co/we-dream/posttrain-g1-latent-10kh) | `checkpoints/we-dream-g1-latent-10kh/` |

This checkpoint was saved at **32,000 post-training steps** and occupies about 46 GB.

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

## Optional ModelScope mirrors

<details>
<summary>Download the four mirrored pretraining models from ModelScope</summary>

ModelScope mirrors are available for [hand 2kh](https://modelscope.ai/models/Boqian_Li/we-dream-hand-2kh), [latent 2kh](https://modelscope.ai/models/Boqian_Li/we-dream-latent-2kh), [latent 5kh](https://modelscope.ai/models/Boqian_Li/we-dream-latent-5kh) and [latent 10kh](https://modelscope.ai/models/Boqian_Li/we-dream-latent-10kh). Action-free and G1 models are available through Hugging Face above.

Sign in to ModelScope.ai and request access on each model page. Use a token from the same account ([access tokens](https://modelscope.ai/my/myaccesstoken)).

```bash
python -m pip install modelscope-hub==0.4.6
read -rsp "ModelScope.ai token: " MODELSCOPE_API_TOKEN
export MODELSCOPE_API_TOKEN

# Download one mirror.
python scripts/tools/download_pretrained_checkpoint.py we-dream-latent-10kh
```

The other choices are `we-dream-hand-2kh`, `we-dream-latent-2kh`, `we-dream-latent-5kh`, or `all` for all four mirrors.

> Downloads verify SHA256 and all referenced weight shards. Rerun the command to resume.

> **Download options:** `MAX_WORKERS=128` (override with `--workers`); `--checkpoint-root=checkpoints`.
>
</details>

## Exporting your own checkpoints

Released WE-Dream checkpoints use safetensors and load directly; checkpoints from FSDP2 pretraining use DCP (`model_dcp/`) by default and need the export step below.

### Export FSDP2 checkpoints for finetuning

For checkpoints from your own FSDP2 training run, export `model_dcp/` to safetensors for finetuning or deployment. Run these commands in the training environment on a host with sufficient CPU RAM and disk space:

```bash
python scripts/tools/export_fsdp2_dcp_to_hf.py \
  --checkpoint-dir checkpoints/we-dream-hand/checkpoint-50000 --dtype keep
python scripts/tools/verify_exported_hf_ckpt.py \
  checkpoints/we-dream-hand/checkpoint-50000 --against-dcp
```

> `--dtype keep` preserves the saved dtype for exact verification. Use `--dtype bf16` for smaller files, and omit `--against-dcp` when checking that export. Export is in place by default; set `--output-dir` to write elsewhere.

### ZeRO-3 to FSDP2 resume

To resume a ZeRO-3 training run with FSDP2, convert the checkpoint together with its optimizer and scheduler state:

```bash
python scripts/tools/convert_deepspeed_ckpt_for_fsdp2.py \
  --ds-ckpt-dir checkpoints/we-dream-zero3/checkpoint-2000 \
  --output-dir checkpoints/we-dream-fsdp2/checkpoint-2000 \
  --weights fp32
```

This reconstructs FP32 weights and Adam moments, and copies scheduler/trainer state and experiment metadata for FSDP2 continuation.
