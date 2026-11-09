<h1 align="center">
  <img src="assets/we-dream-title.svg" alt="WE-Dream" width="320">
</h1>
<h2 align="center">Generalizable Humanoid World-Action Models<br>with Latent-Action Pretraining and Routed Attention</h2>

<p align="center">
  <img src="assets/readme/arxiv.svg" alt="arXiv" height="20" title="arXiv link coming at release">
  <a href="https://liangheng121.github.io/WE-Dream-web/"><img src="assets/readme/website.svg" alt="Project Page" height="20"></a>
  <a href="https://huggingface.co/collections/we-dream/we-dream-models-6aefa87e77183066b341aabe"><img src="assets/readme/models.svg" alt="Models on Hugging Face" height="20"></a>
  <a href="https://huggingface.co/collections/we-dream/we-dream-datasets-6aefa87f87f725ebce22448b"><img src="assets/readme/datasets.svg" alt="Datasets on Hugging Face" height="20"></a>
</p>

<p align="center">
  <img src="assets/teaser_overview.png" alt="WE-Dream overview: human-video pretraining, routed attention, robot post-training and generalization evaluation" width="100%">
</p>

<a id="overview"></a>

## ✨ Overview

WE-Dream is a humanoid world-action model (WAM) for whole-body control. Through latent-action pretraining on up to 10,000 hours of human egocentric video and joint post-training on nine long-horizon household tasks, it learns a single generalist policy for Unitree G1. Routed attention retains video prediction as a training objective while enabling action prediction without generating future video at deployment. We evaluate the policy on in-distribution tasks, new positions, objects and backgrounds, and unseen skill compositions.

## 📢 News

- **2026-11-08**. [Model checkpoints](docs/CHECKPOINTS.md) and [datasets](docs/DATA.md) are available.

## 🧭 Table of Contents

- [Installation](#installation)
- [Models and datasets](#models-and-datasets)
- [Inference](#inference)
  - [Inference on recorded data](docs/DEPLOYMENT.md#open-loop-client-no-robot)
  - [Real-robot deployment](docs/SONIC.md)
- [Pretraining](#pretraining)
- [Post-training](#post-training)
  - [Teleoperation and data collection](docs/TELEOP.md)
  - [Training on a new embodiment](docs/NEW_EMBODIMENT.md)
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)

---

<a id="installation"></a>

## 🚀 Installation

Clone the repository, then run the following steps from its root:

```bash
git clone https://github.com/YueWangWE/WE-Dream.git
cd WE-Dream
```

1. [Install the environment](docs/ENVIRONMENT.md) for training or inference.
2. [Download the base model files](docs/CHECKPOINTS.md#base-model-files): the Wan2.1 components and UMT5-XXL tokenizer are also required when loading WE-Dream checkpoints.

<a id="models-and-datasets"></a>

## 🤗 Models and datasets

| Resource | Available releases | Download guide |
|---|---|---|
| Pretrained models | Action-free 2k, hand-action 2k, latent-action 2k / 5k / 10k | [Models](docs/CHECKPOINTS.md#we-dream-pretrained-models) |
| Post-trained model | G1 policy initialized from latent-action 10k | [G1 model](docs/CHECKPOINTS.md#g1-finetuned-models) |
| Pretraining data | EgoDex and EgoVerse with latent-action or hand-action labels | [Datasets](docs/DATA.md#pretraining-data) |
| Post-training data | G1 demonstrations | [G1 dataset](docs/DATA.md#g1-real-robot-data) |

EgoWE is not included in the public data release.

<a id="inference"></a>

## 🤖 Inference

Use the [G1 model](docs/CHECKPOINTS.md#g1-finetuned-models) and [recorded-data client](docs/DEPLOYMENT.md#open-loop-client-no-robot) to run offline inference without a robot. For real-robot operation, set up the [SONIC robot stack](docs/SONIC.md) and [G1 hardware](docs/HARDWARE.md), then start the [policy server and client](docs/DEPLOYMENT.md).

<a id="pretraining"></a>

## 🧠 Pretraining

We provide latent-action, hand-action, and action-free recipes using approximately 2,000 hours of EgoDex and EgoVerse data. See the [pretraining guide](docs/PRETRAIN.md) for data preparation and launch commands.

<a id="post-training"></a>

## 🦾 Post-training

Download a pretrained model and the G1 dataset, then follow the [G1 post-training guide](docs/G1_FINETUNE.md). To collect your own data, use the [teleoperation and recording guide](docs/TELEOP.md), then [convert the SONIC recordings](docs/G1_FINETUNE.md#convert-selected-training-recordings) to the training format.

<a id="acknowledgments"></a>

## 🙏 Acknowledgments

We thank WorldEngine AI for data resources and technical support, and Jiawei Yang for helpful discussions on pretraining and the manuscript.

<a id="citation"></a>

## 📖 Citation

BibTeX will be available with the arXiv release.

---

<a id="license-and-attribution"></a>

Licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE.md) for third-party attributions; model weights and datasets retain their respective licenses.
