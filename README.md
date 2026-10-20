<h1 align="center">WE-Dream: Generalizable Humanoid World-Action Models<br>with Latent-Action Pretraining and Routed Attention</h1>

<!-- TODO: Replace the three placeholder links with the official project page, arXiv paper and license. -->
<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/Project_Page-TODO-4F7FA4?style=flat-square" alt="Project page — link coming soon"></a>
  <a href="#"><img src="https://img.shields.io/badge/arXiv-TODO-8C75A0?style=flat-square" alt="arXiv — link coming soon"></a>
  <a href="#"><img src="https://img.shields.io/badge/License-TBD-548D83?style=flat-square" alt="License — to be confirmed"></a>
</p>

<p align="center">
  <img src="assets/teaser_overview.png" alt="WE-Dream overview: human-video pretraining, routed attention, robot post-training and generalization evaluation" width="100%">
</p>

## Overview

TODO: Add the project introduction.

## News & Updates

- **TODO:** Add release dates and announcements.

## Table of Contents

| Topic | Links |
|---|---|
| Setup and downloads | [Get started](#get-started) · [Environments](docs/ENVIRONMENT.md) · [Model downloads and conversion](docs/CHECKPOINTS.md) |
| Data and training | [Processed datasets](docs/DATA.md) · [Pretraining](docs/PRETRAIN.md) · [G1 finetuning](docs/G1_FINETUNE.md) · [New embodiment](docs/NEW_EMBODIMENT.md) |
| Model and action representations | [Model and routed attention](docs/MODEL.md) · [Hand-action definition](docs/HAND_ACTION.md) · [Minimal LAM example](docs/LATENT_ACTION.md) |
| Evaluation and deployment | [Open-loop evaluation](docs/DEPLOYMENT.md#open-loop-client-no-robot) · [Server and client](docs/DEPLOYMENT.md) · [Hardware and services](docs/HARDWARE.md) |
| Project maintenance | [Development checks](#development-checks) · [Release review](docs/RELEASE_REVIEW.md) · [Acknowledgments](#acknowledgments) · [License and attribution](#license-and-attribution) |

## Get started

Pretraining datasets and four pretrained models are available on ModelScope. G1 data and G1-finetuned checkpoint links are coming soon.

All commands run from the repository root. Start with the common setup:

1. [Install the environment](docs/ENVIRONMENT.md): use the H100 environment for training or the RTX 5090 environment for deployment.
2. [Download the base model files](docs/CHECKPOINTS.md#base-model-files): Wan2.1 model files and the UMT5-XXL tokenizer, under `checkpoints/`. The LAM checkpoint is optional and only needed for the extraction example.

Then follow the workflow for your goal.

### Reproduce pretraining

Download the processed [EgoDex and EgoVerse datasets](docs/DATA.md#pretraining-data) into `data/pretrain/`, then run the [latent-action, hand-action or action-free recipe](docs/PRETRAIN.md#launch). These scripts use the `2kh` setup (approximately 2,000 hours of public data). To use your resulting FSDP2 checkpoint for robot finetuning, [export it to safetensors](docs/CHECKPOINTS.md#export-fsdp2-checkpoints-for-finetuning).

### Finetune on G1 data

Choose a [WE-Dream pretrained model](docs/CHECKPOINTS.md#we-dream-pretrained-models): `2kh` hand action, or `2kh` / `5kh` / `10kh` latent action. Download the [processed G1 data](docs/DATA.md#g1-real-robot-data), then follow the [finetuning quick start](docs/G1_FINETUNE.md#processed-example-dataset). This robot dataset is both a public data release and an example for running the finetuning workflow. To adapt to another robot, see [new embodiment](docs/NEW_EMBODIMENT.md).

### Run a G1 policy

Download one of the [G1 finetuned checkpoints](docs/CHECKPOINTS.md#g1-finetuned-models). For recorded-data evaluation, follow the [open-loop client instructions](docs/DEPLOYMENT.md#open-loop-client-no-robot). For a real robot, complete the [hardware and robot-service setup](docs/HARDWARE.md), then start the [policy server and client](docs/DEPLOYMENT.md). The hardware guide contains placeholders for the deployment team to complete.

## Development checks

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The CPU suite covers recipe configuration, checkpoint target migration/export, G1 conversion/shuffle alignment, LAM pair encoding, RTC request settings, dataset download/extraction safety and checkpoint download integrity. It does not replace full training, a real checkpoint replay, RTX 5090 testing or robot integration.

## Acknowledgments

We thank WorldEngine for providing resources and Jiawei Yang for discussions on pretraining.

## License and attribution

The project license will be added before the official release.

The implementation derives from *World Action Models Are Zero-shot Policies*, Wan, and other upstream components. See [attributions and license status](NOTICE.md). Existing source copyright headers are preserved.
