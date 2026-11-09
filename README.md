<h1 align="center">
  <img src="assets/we-dream-title.svg" alt="WE-Dream" width="320">
</h1>
<h2 align="center">Generalizable Humanoid World-Action Models<br>with Latent-Action Pretraining and Routed Attention</h2>

<p align="center">
  <a href="https://liangheng121.github.io/WE-Dream-web/"><img src="https://img.shields.io/badge/Project_Page-4F7FA4?style=flat-square" alt="Project page"></a>
  <a href="https://huggingface.co/collections/we-dream/we-dream-models-6aefa87e77183066b341aabe"><img src="https://img.shields.io/badge/Models-8C75A0?style=flat-square" alt="Models on Hugging Face"></a>
  <a href="https://huggingface.co/collections/we-dream/we-dream-datasets-6aefa87f87f725ebce22448b"><img src="https://img.shields.io/badge/Datasets-548D83?style=flat-square" alt="Dataset collection on Hugging Face"></a>
</p>

<p align="center">
  <img src="assets/teaser_overview.png" alt="WE-Dream overview: human-video pretraining, routed attention, robot post-training and generalization evaluation" width="100%">
</p>

<a id="overview"></a>

## Overview

WE-Dream is a humanoid world-action model (WAM) that learns from up to 10,000 hours of human egocentric video through latent-action pretraining. Routed attention retains video prediction as a training objective while enabling action-only inference. After post-training on nine household tasks, a single Unitree G1 policy performs whole-body manipulation and generalizes to new objects, placements, backgrounds, and task compositions.

## News

Code, models, and datasets are available.

[Installation](#installation) · [Models and datasets](#models-and-datasets) · [Inference](#inference) · [Pretraining](#pretraining) · [Post-training](#post-training)

## Installation

Run commands from the repository root:

1. [Install the environment](docs/ENVIRONMENT.md) for training or inference.
2. [Download the base model files](docs/CHECKPOINTS.md#base-model-files): the Wan2.1 components and UMT5-XXL tokenizer are also required when loading WE-Dream checkpoints.

## Models and datasets

| Resource | Available releases | Download guide |
|---|---|---|
| Pretrained models | Action-free 2k, hand-action 2k, latent-action 2k / 5k / 10k | [Models](docs/CHECKPOINTS.md#we-dream-pretrained-models) |
| Post-trained model | G1 policy initialized from latent-action 10k | [G1 model](docs/CHECKPOINTS.md#g1-finetuned-models) |
| Pretraining data | EgoDex and EgoVerse with latent-action or hand-action labels | [Datasets](docs/DATA.md#pretraining-data) |
| Post-training data | G1 demonstrations | [G1 dataset](docs/DATA.md#g1-real-robot-data) |

Models and G1 data are hosted on Hugging Face. The pretraining datasets are hosted on ModelScope, with a [Hugging Face index](https://huggingface.co/datasets/we-dream/pretraining-data). EgoWE is not included in the public data release.

## Inference

Use the [G1 model](docs/CHECKPOINTS.md#g1-finetuned-models) and [recorded-data client](docs/DEPLOYMENT.md#open-loop-client-no-robot) to run offline inference without a robot. For real-robot operation, set up the [SONIC robot stack](docs/SONIC.md) and [G1 hardware](docs/HARDWARE.md), then start the [policy server and client](docs/DEPLOYMENT.md).

## Pretraining

We provide latent-action, hand-action, and action-free recipes using approximately 2,000 hours of EgoDex and EgoVerse data. See the [pretraining guide](docs/PRETRAIN.md) for data preparation and launch commands.

## Post-training

Download a pretrained model and the G1 dataset, then follow the [G1 post-training guide](docs/G1_FINETUNE.md). To collect your own data, use the [teleoperation and recording guide](docs/TELEOP.md), then [convert the SONIC recordings](docs/G1_FINETUNE.md#convert-selected-training-recordings) to the training format.

## Acknowledgments

We thank WorldEngine AI for data resources and technical support, and Jiawei Yang for helpful discussions on pretraining and the manuscript.

<a id="license-and-attribution"></a>

## License

A project-wide license has not yet been specified.

The implementation derives from *World Action Models Are Zero-shot Policies*, Wan, and other upstream components. See [third-party notices](NOTICE.md). Existing source copyright headers are preserved.
