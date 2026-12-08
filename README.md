<h1 align="center">
  <img src="assets/we-dream-title.svg" alt="WE-Dream" width="320">
</h1>
<h2 align="center">Generalizable Humanoid World-Action Models<br>with Latent-Action Pretraining and Routed Attention</h2>

<p align="center">
  <a href="https://arxiv.org/abs/2612.10741"><img src="assets/readme/arxiv.svg" alt="arXiv" height="24"></a>&nbsp;&nbsp;
  <a href="https://yuewangwe.github.io/WE-Dream/"><img src="assets/readme/website.svg" alt="Project Page" height="24"></a>&nbsp;&nbsp;
  <a href="https://huggingface.co/collections/we-dream/we-dream-models-6aefa87e77183066b341aabe"><img src="assets/readme/models.svg" alt="Models on Hugging Face" height="24"></a>&nbsp;&nbsp;
  <a href="https://huggingface.co/collections/we-dream/we-dream-datasets-6aefa87f87f725ebce22448b"><img src="assets/readme/datasets.svg" alt="Datasets on Hugging Face" height="24"></a>
</p>

<p align="center">
  <img src="assets/teaser_overview.png" alt="WE-Dream overview: human-video pretraining, routed attention, robot post-training and generalization evaluation" width="100%">
</p>

<a id="overview"></a>

## ✨ Overview

WE-Dream is a humanoid world-action model (WAM) for whole-body control. Through latent-action pretraining on up to 10,000 hours of human egocentric video and joint post-training on nine household task families, it learns a single generalist policy for Unitree G1. Routed attention retains video prediction as a training objective while enabling action prediction without generating future video at deployment. Compared with the strongest external baseline in each setting, WE-Dream improves success rates by 42.2 percentage points on in-distribution tasks, 51.7 on generalization to new conditions, and 65.0 on unseen skill compositions.

## 📢 News

- **2026-12-08**. Our [paper](https://arxiv.org/abs/2612.10741) is now available on arXiv.
- **2026-11-16**. [Model checkpoints](https://huggingface.co/collections/we-dream/we-dream-models-6aefa87e77183066b341aabe) and [datasets](https://huggingface.co/collections/we-dream/we-dream-datasets-6aefa87f87f725ebce22448b) are available.

## 🧭 Table of Contents

- [Installation](#installation)
- [Models and datasets](#models-and-datasets)
- [Inference](#inference)
  - [Real-robot deployment](docs/DEPLOYMENT.md)
- [Pretraining](#pretraining)
- [Post-training](#post-training)
  - [Teleoperation and data collection](docs/TELEOP.md)
  - [Training on a new embodiment](docs/NEW_EMBODIMENT.md)
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)

---

<a id="installation"></a>

## 🚀 Installation

```bash
git clone https://github.com/YueWangWE/WE-Dream.git
cd WE-Dream
```

**H100 training**

```bash
conda create -n we-dream-train python=3.11 -y
conda activate we-dream-train
# When the host lacks a compatible CUDA 12.8 build toolchain:
conda install -y -c nvidia -c conda-forge cuda-toolkit=12.8 gcc_linux-64=13 gxx_linux-64=13
# Install training dependencies, including Torch 2.8.0 and torchvision 0.23.0.
python -m pip install -e '.[train]' --extra-index-url https://download.pytorch.org/whl/cu128
MAX_JOBS=8 python -m pip install --no-build-isolation flash-attn==2.8.3.post1
python -m pip install torchao==0.17.0
python -m pip check
```

**RTX 5090 inference**

```bash
conda create -n we-dream-deploy python=3.11 -y
conda activate we-dream-deploy
# Optional: skip if CUDA 12.8 nvcc and a compatible C++ compiler are already available.
# Otherwise install the build toolchain before the pip packages.
conda install -y -c nvidia -c conda-forge cuda-toolkit=12.8 gcc_linux-64=13 gxx_linux-64=13
python -m pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
# The deployment environment uses torchao 0.17.0 and Triton 3.6.0.
python -m pip install -e '.[deploy]'
# Build locally for this Torch version; do not reuse pip's wheel cache.
FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=4 NVCC_THREADS=2 \
  python -m pip install --no-build-isolation --no-cache-dir flash-attn==2.8.3.post1
python -m pip check
```

> **Note:** If FlashAttention raises `undefined symbol` on import, uninstall it and reinstall the pinned version in the active environment with `FLASH_ATTENTION_FORCE_BUILD=TRUE`, `--no-build-isolation` and `--no-cache-dir` to force a rebuild.

<a id="models-and-datasets"></a>

## 🤗 Models and datasets

| Resource | Download | Use |
|---|---|---|
| Pretrained&nbsp;models | [Action-free&nbsp;2kh](https://huggingface.co/we-dream/pretrain-action-free-2kh),&nbsp;[hand-action&nbsp;2kh](https://huggingface.co/we-dream/pretrain-hand-2kh),&nbsp;latent-action&nbsp;[2kh](https://huggingface.co/we-dream/pretrain-latent-2kh)&nbsp;/&nbsp;[5kh](https://huggingface.co/we-dream/pretrain-latent-5kh)&nbsp;/&nbsp;[10kh](https://huggingface.co/we-dream/pretrain-latent-10kh) | Initialize&nbsp;post-training |
| Post-trained&nbsp;model | [Latent-action&nbsp;10kh&nbsp;post-trained&nbsp;model](https://huggingface.co/we-dream/posttrain-g1-latent-10kh) | Run&nbsp;inference |
| Pretraining&nbsp;data | [EgoDex&nbsp;and&nbsp;EgoVerse&nbsp;with&nbsp;latent-action&nbsp;or&nbsp;hand-action&nbsp;labels](docs/DATA.md) | Reproduce&nbsp;pretraining |
| Post-training&nbsp;data | [Robot&nbsp;demonstrations](https://huggingface.co/datasets/we-dream/g1-post-training-dataset) | Train&nbsp;robot&nbsp;policies |

> EgoWE is not included in the public data release.

Accept the access terms on each WE-Dream model or dataset page on HF, then log in with the [HF CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) using a [read token](https://huggingface.co/settings/tokens) from the same account:

```bash
hf auth login
```

**Base model files**

```bash
# Wan2.1 provides the model weights, T5, CLIP and VAE.
hf download Wan-AI/Wan2.1-I2V-14B-480P \
  --local-dir checkpoints/Wan2.1-I2V-14B-480P

# Download the UMT5 tokenizer files.
hf download google/umt5-xxl \
  config.json special_tokens_map.json spiece.model tokenizer.json tokenizer_config.json \
  --local-dir checkpoints/umt5-xxl
```

**Post-trained model and data**

```bash
hf download we-dream/posttrain-g1-latent-10kh \
  --local-dir checkpoints/we-dream-g1-latent-10kh

hf download we-dream/g1-post-training-dataset \
  --repo-type dataset \
  --local-dir data/g1_sonic_lerobot_we-dream-release
```

**Pretrained model**

```bash
# Latent-action 10kh initializes the post-training example below.
hf download we-dream/pretrain-latent-10kh \
  --local-dir checkpoints/we-dream-latent-10kh
```

See the [model guide](docs/CHECKPOINTS.md) for other models and related settings, and the [data guide](docs/DATA.md) for other datasets and data formats.

<a id="inference"></a>

## 🤖 Inference

Use the post-trained model to predict actions from recorded images, states and task instructions, without connecting a robot.

Open two terminals in the repository directory:

**Server (terminal 1)**

```bash
conda activate we-dream-deploy
MODEL_PATH=checkpoints/we-dream-g1-latent-10kh \
  bash scripts/serve/serve.sh fp8
```

**Client (terminal 2)**

```bash
conda activate we-dream-deploy
# Run after the policy server is ready.
PYTHONPATH=. python scripts/serve/g1_sonic_test_client.py \
  --host 127.0.0.1 --port 5000 \
  --video-dir data/g1_sonic_lerobot_we-dream-release/videos/chunk-000/observation.images.head \
  --video-name episode_000001.mp4 --num-chunks 24 \
  --prompt "pick up the gray hippo toy and place it into the orange bowl" \
  --action-only --include-neck
```

The client reports L1/MSE between predicted and recorded actions.

See the [inference and deployment guide](docs/DEPLOYMENT.md) for additional inference options and real-robot deployment.

<a id="pretraining"></a>

## 🧠 Pretraining

Latent-action pretraining uses approximately 2,000 hours of EgoDex and EgoVerse data and initializes from Wan2.1.

Default configuration: **4 nodes × 8 GPUs, FSDP2, 50,000 steps**.

```bash
conda activate we-dream-train
sbatch scripts/train/pretrain_latent.sh
```

See the [pretraining guide](docs/PRETRAIN.md) for data preparation and other pretraining settings.

<a id="post-training"></a>

## 🦾 Post-training

Train a robot policy using the latent-action 10kh pretrained model and the post-training dataset.

Default configuration: **1 node × 8 GPUs, ZeRO-3, 40,000 steps**.

```bash
conda activate we-dream-train
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-10kh \
G1_DATA_ROOT=data/g1_sonic_lerobot_we-dream-release \
  sbatch scripts/train/finetune_g1.sh
```

See the [post-training guide](docs/G1_FINETUNE.md) for other training settings and data conversion, [teleoperation guide](docs/TELEOP.md) for data collection, and [embodiment guide](docs/NEW_EMBODIMENT.md) for adapting to another robot.

<a id="acknowledgments"></a>

## 🙏 Acknowledgments

We thank WorldEngine AI for data resources and technical support, and Jiawei Yang for helpful discussions on pretraining and the manuscript.

<a id="citation"></a>

## 📖 Citation

```bibtex
@misc{heng2026wedreamgeneralizablehumanoidworldaction,
  title={WE-Dream: Generalizable Humanoid World-Action Models with Latent-Action Pretraining and Routed Attention},
  author={Liang Heng and Boqian Li and Weiduo Yuan and Hongyi Jing and Songlin Wei and Jionghao Wang and Xiawei Liu and Muchen Xu and Haoyi Lin and Henghui Bao and Haonan Chang and Di Huang and Yue Wang},
  year={2026},
  eprint={2612.10741},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.10741},
}
```

---

<a id="license-and-attribution"></a>

Licensed under [MIT](LICENSE). See [NOTICE](NOTICE.md) for third-party attributions; model weights and datasets retain their respective licenses.
