# WE-Dream

Human-video pretraining, routed video/action modeling, and whole-body robot finetuning and deployment.

The release includes three pretraining recipes (latent action, hand action, action-free), G1 SONIC finetuning with neck control, and quantized/RTC inference. Training uses H100-class GPUs; the default deployment recipe uses one RTX 5090 with RTC and quantization.

**Paper:** link to be added. **Release status:** pretraining datasets and the four pretrained models are available on ModelScope. G1 data and G1-finetuned checkpoint links are pending.

## Get started

All commands run from the repository root. Start with the common setup:

1. [Install the environment](docs/ENVIRONMENT.md): use the H100 environment for training or the RTX 5090 environment for deployment.
2. [Download the base model files](docs/CHECKPOINTS.md#base-model-files): Wan2.1 model files and the UMT5-XXL tokenizer, under `checkpoints/`. The LAM checkpoint is optional and only needed for the extraction example.

Then follow the workflow for your goal.

### Reproduce pretraining

Download the processed [EgoDex and EgoVerse datasets](docs/DATA.md#pretraining-data) into `data/pretrain/`, then run the [latent-action, hand-action or action-free recipe](docs/PRETRAIN.md#launch). These scripts use the `2kh-data` setup (approximately 2,000 hours of public data). To use your resulting FSDP2 checkpoint for robot finetuning, [export it to safetensors](docs/CHECKPOINTS.md#export-fsdp2-checkpoints-for-finetuning).

### Finetune on G1 data

Choose a [WE-Dream pretrained model](docs/CHECKPOINTS.md#we-dream-pretrained-models): `2kh-data` hand action, or `2kh-data` / `5kh-data` / `10kh-data` latent action. Download the [processed G1 data](docs/DATA.md#g1-real-robot-data), then follow the [finetuning quick start](docs/G1_FINETUNE.md#processed-example-dataset). This robot dataset is both a public data release and an example for running the finetuning workflow. To adapt to another robot, see [new embodiment](docs/NEW_EMBODIMENT.md).

### Run a G1 policy

Download one of the [G1 finetuned checkpoints](docs/CHECKPOINTS.md#g1-finetuned-models). For recorded-data evaluation, follow the [open-loop client instructions](docs/DEPLOYMENT.md#open-loop-client-no-robot). For a real robot, complete the [hardware and robot-service setup](docs/HARDWARE.md), then start the [policy server and client](docs/DEPLOYMENT.md). The hardware guide contains placeholders for the deployment team to complete.

### Preview commands

```bash
# Print commands without loading a model or launching a job.
DRY_RUN=1 bash scripts/train/pretrain_latent.sh
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-2kh-data \
  DRY_RUN=1 bash scripts/train/finetune_g1.sh
MODEL_PATH=checkpoints/we-dream-g1-latent-2kh-data \
  DRY_RUN=1 bash scripts/serve/serve.sh rtc-fp8
```

## Documentation

| Topic | Guide |
|---|---|
| H100 training and RTX 5090 deployment environments | [Environment](docs/ENVIRONMENT.md) |
| Base model files, WE-Dream checkpoint downloads and conversion | [Checkpoints](docs/CHECKPOINTS.md) |
| Processed-data downloads, layout and sample reader | [Data](docs/DATA.md) |
| Latent-action, hand-action and action-free pretraining | [Pretraining](docs/PRETRAIN.md) |
| G1 processed-data quick start, format and finetuning | [G1 finetuning](docs/G1_FINETUNE.md) |
| Model, routed attention, inference modes and acceleration | [Model](docs/MODEL.md) |
| 48-D hand action and coordinate conventions | [Hand action](docs/HAND_ACTION.md) |
| Minimal two-frame LAM extraction sample | [Latent action](docs/LATENT_ACTION.md) |
| Add a new robot embodiment | [New embodiment](docs/NEW_EMBODIMENT.md) |
| Robot hardware and external services — deployment-team TODOs | [Hardware](docs/HARDWARE.md) |
| Server/client commands, parameters, replay and troubleshooting | [Deployment](docs/DEPLOYMENT.md) |
| Items awaiting author/deployment-team review | [Release review](docs/RELEASE_REVIEW.md) |

## Attribution

The implementation derives from *World Action Models Are Zero-shot Policies*, Wan, and other upstream components. See [attributions and license status](NOTICE.md). Existing source copyright headers are preserved.

## Development checks

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The CPU suite covers recipe configuration, checkpoint target migration/export, G1 conversion/shuffle alignment, LAM pair encoding, RTC request settings, dataset download/extraction safety and checkpoint download integrity. It does not replace full training, a real checkpoint replay, RTX 5090 testing or robot integration.
