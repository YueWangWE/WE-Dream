# G1 post-training

<a id="processed-example-dataset"></a>
<a id="finetune"></a>

Install the [training environment](../README.md#installation), then download the [base files and pretrained model](CHECKPOINTS.md) and [post-training dataset](DATA.md).

## Training command

The example uses the latent-action 10kh pretrained model and the released post-training dataset.

Default configuration: **1 node × 8 GPUs with ZeRO-3**.

```bash
conda activate we-dream-train
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-10kh \
G1_DATA_ROOT=data/g1_sonic_lerobot_we-dream-release \
  sbatch scripts/train/finetune_g1.sh
```

## Training configuration

| Option | Finetuning default |
|---|---|
| `sbatch --nodes` / `--backend` | `1` / `zero3` |
| `MAX_STEPS` | `40000` |
| `LEARNING_RATE` / `WARMUP_RATIO` / `WEIGHT_DECAY` | `1e-5` / `0.05` / `1e-5` |
| `MAX_STATE_DIM` / `MAX_ACTION_DIM` | `45` / `80` |
| `G1_DATA_ROOT` | `data/g1_sonic_lerobot_we-dream-release` |
| `OUTPUT_DIR` | `checkpoints/we-dream-g1` |

> `PRETRAINED_MODEL_PATH` can point to a released model or your own [exported safetensors checkpoint](CHECKPOINTS.md#export-fsdp2-checkpoints-for-finetuning); leave it unset to initialize from Wan2.1.
>
> The compiled FSDP2 recipe may run out of GPU memory on a single node; the default uses ZeRO-3.
>
> The published post-trained model uses the checkpoint at step 32,000.

See the [pretraining guide](PRETRAIN.md) for additional parameters, resource settings and command syntax.

## State and action format

| Vector | Slice | Contents |
|---|---|---|
| State, 45-D | `[0:29]` | Body qpos |
| | `[29:43]` | Left/right hand joints |
| | `[43:45]` | Neck `[yaw,pitch]`, radians |
| Action, 80-D | `[0:14]` | Left/right hand targets |
| | `[14:16]` | Neck `[yaw,pitch]`, radians |
| | `[16:80]` | SONIC token, 64-D |

The [teleoperation recorder](TELEOP.md) writes LeRobot v2.1 episodes. Conversion reorders `observation.state` into body and hand state, appends `observation.neck_state`, and combines hand targets from `action.wbc` with `action.neck` and `action.motion_token`. Images come from `observation.images.ego_view`. Training uses absolute actions (`relative_action=false`).

> Conversion preserves the recorded neck angles: states are measured motor angles and actions are commanded angles. In the supplied Pico setup, measured pitch has the opposite sign of commanded pitch; yaw has the same sign. See the [neck convention](HARDWARE.md#neck).

<a id="record-demonstrations"></a>
<a id="convert-selected-training-recordings"></a>

## Use your own recordings

The G1 dataset is already processed. The conversion instructions below are only needed for your own recordings.

[Record demonstrations](TELEOP.md), then convert all selected recording directories together:

```bash
python scripts/data/convert_sonic_lerobot_to_we_dream.py \
  --input-dir outputs/<session-1> outputs/<session-2> \
  --output-root data/g1_sonic_lerobot_we-dream-release \
  --include-neck \
  --train-ratio 1 --val-ratio 0 --test-ratio 0 --shuffle-seed 42
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/g1_sonic_lerobot_we-dream-release --embodiment-tag g1_sonic_neck \
  --state-keys '{"qpos":[0,29],"hand_joints":[29,43],"neck":[43,45]}' \
  --action-keys '{"hand_joints":[0,14],"neck":[14,16],"token":[16,80]}' \
  --task-key annotation.task
# Optional: validate the data and build one CPU training batch.
python examples/validate_g1_dataset.py --root data/g1_sonic_lerobot_we-dream-release
```

The input directories may contain different tasks; each episode keeps the instruction recorded with `--task-prompt`.

> `--shuffle-seed` mixes sessions before assigning episode IDs and records the mapping in `meta/episode_order.json`. This improves shard diversity and complements runtime shuffling.
>
> The recording converters and both G1 clients pad ZED frames from 672×376 to 672×384 with eight black rows at the bottom, keeping training and inference image geometry consistent. The RTC client's optional RealSense path uses 640×480 images; see [camera preprocessing](HARDWARE.md#camera).

## Adapt to another robot

For another robot, see the [custom embodiment guide](NEW_EMBODIMENT.md) for camera, state, and action configuration and an 8-D arm example.

## Optional checks

```bash
conda activate we-dream-train
# Inspect one processed episode.
python examples/read_prepared_dataset.py \
  --root data/g1_sonic_lerobot_we-dream-release --state-dim 45 --action-dim 80

# Preview the default launch configuration.
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-10kh \
G1_DATA_ROOT=data/g1_sonic_lerobot_we-dream-release \
  DRY_RUN=1 bash scripts/train/finetune_g1.sh
```
