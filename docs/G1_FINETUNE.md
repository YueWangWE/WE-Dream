# G1 post-training

Post-training adapts a pretrained WE-Dream model to G1 using hand and neck targets together with SONIC action tokens.

<a id="processed-example-dataset"></a>

## Post-train on G1

Download the [processed G1 data](DATA.md#g1-real-robot-data) and a [WE-Dream pretrained model](CHECKPOINTS.md#we-dream-pretrained-models). The default data root is `data/g1_sonic_lerobot_we-dream-release/`, containing `meta/`, `data/` and `videos/`.

> **Data:** neck-enabled GEAR, 45-D state / 80-D action. Keep the supplied normalization metadata; see [dataset layout](DATA.md#dataset-layout).

After installing the [training environment](ENVIRONMENT.md#h100-training) and downloading the [base model files](CHECKPOINTS.md#base-model-files):

```bash
conda activate we-dream-train
python examples/read_prepared_dataset.py --root data/g1_sonic_lerobot_we-dream-release --state-dim 45 --action-dim 80
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-10kh \
  DRY_RUN=1 bash scripts/train/finetune_g1.sh
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-10kh \
  sbatch scripts/train/finetune_g1.sh
```

This command uses 1 node × 8 GPUs with ZeRO-3 and initializes from the 10k latent-action model. Change `PRETRAINED_MODEL_PATH` or `G1_DATA_ROOT` as needed. The sample reader checks the data layout; `DRY_RUN=1` prints the launch command without starting training.

The G1 dataset is already processed. The conversion instructions below are only needed for your own recordings.

## State and action format

| Vector | Slice | Contents |
|---|---|---|
| State, 45-D | `[0:29]` | Body qpos |
| | `[29:43]` | Left/right hand joints |
| | `[43:45]` | Neck `[yaw,pitch]`, radians |
| Action, 80-D | `[0:14]` | Left/right hand targets |
| | `[14:16]` | Neck `[yaw,pitch]`, radians |
| | `[16:80]` | SONIC token, 64-D |

The SONIC LeRobot recordings below store `observation.state`, `action.wbc`, `action.motion_token`, and, for neck-enabled recordings, `observation.neck_state` and `action.neck`. The converter maps body and hand joints from robot-model order into the layout above. Training uses absolute actions (`relative_action=false`), notwithstanding the historical YAML filename.

For older JSON/image recordings, `convert_g1_sonic_to_lerobot.py` reads `states.qpos`, `states.hand_joints`, `states.neck`, `actions.hand_joints`, `actions.neck`, `actions.token`, and an `image` path under `color/`. `states.quat`, `actions.qpos` and the top-level `token` are not used as training action/state fields.

> The neck convention in the deployment guide is Pico-compatible: when combining recordings, its documented SlimeVR convention negates both **action** yaw and pitch; measured neck states are unchanged. The downstream motor sign configuration must agree. Confirm the actual recording convention before applying a sign change; directory names alone are not reliable. No automatic sign correction is performed here.

## Record demonstrations

Teleoperate the G1 and record raw episodes as in [G1 teleoperation and recording](TELEOP.md).

## Convert selected training recordings

Pass one or more recorded datasets (`outputs/<timestamp>/` from [TELEOP](TELEOP.md#4-recorded-dataset)):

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
python examples/read_prepared_dataset.py --root data/g1_sonic_lerobot_we-dream-release --state-dim 45 --action-dim 80
```

Each episode keeps the task recorded with `--task-prompt`; `--task-text` overrides it.

> `--shuffle-seed` mixes sessions before assigning episode IDs and records the mapping in `meta/episode_order.json`. This improves shard diversity and complements runtime shuffling.

For multiple tasks, convert each task to a separate root under `data/g1/tasks/`, with its correct `--task-text` and GEAR metadata, then merge:

```bash
python scripts/data/merge_lerobot_multitask.py \
  --input-root data/g1/tasks --output-root data/g1_sonic_lerobot_we-dream-release \
  --ordering stratified --seed 42 --video-mode copy --quantile-mode mixture-minmax
```

The merge utility supports stratified or random episode ordering before renumbering and preserves Parquet/video correspondence. `mixture-minmax` preserves multi-root normalization bounds; `global` recomputes quantiles over the merged data.

## Finetune

```bash
conda activate we-dream-train
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-10kh \
  sbatch scripts/train/finetune_g1.sh
```

> The default is **1 node × 8 GPUs with ZeRO-3**. The compiled FSDP2 recipe may run out of GPU memory on a single node.

Released pretrained models load directly. For weights from your own FSDP2 run, follow [checkpoint export](CHECKPOINTS.md#export-fsdp2-checkpoints-for-finetuning) first and point `PRETRAINED_MODEL_PATH` at the exported directory. Omit `PRETRAINED_MODEL_PATH` to initialize directly from the Wan base model files.

Only the defaults that differ from pretraining are listed here. See [command syntax](PRETRAIN.md#launch), [shared recipe parameters](PRETRAIN.md#recipe-parameters) and [resource/environment options](PRETRAIN.md#allocation-and-environment) for the remaining settings.

| Option | Finetuning default |
|---|---|
| `sbatch --nodes` / `--backend` | `1` / `zero3` (8 GPUs; global batch 32) |
| `MAX_STEPS` | `40000` |
| `LEARNING_RATE` / `WARMUP_RATIO` / `WEIGHT_DECAY` | `1e-5` / `0.05` / `1e-5` |
| `MAX_STATE_DIM` / `MAX_ACTION_DIM` | `45` / `80` |
| `G1_DATA_ROOT` | `data/g1_sonic_lerobot_we-dream-release` |
| `OUTPUT_DIR` | `checkpoints/we-dream-g1` |

The training schedule is 40,000 steps; the published G1 model uses the checkpoint at step 32,000.

> **Mixture and statistics:** one merged G1 root, weight 1, `balance_dataset_weights=false`. With `use_global_metadata=false`, all tasks share that root's statistics. Deployment uses the saved G1 metadata.

## Image preprocessing

The recording converters and both G1 clients pad ZED frames from 672×376 to 672×384 with eight black rows at the bottom, preserving the same image geometry for training and inference. The RTC client's optional RealSense path uses 640×480 images; see [camera preprocessing](HARDWARE.md#camera) when preparing data for your robot.

## Adapt to another robot

The [custom embodiment guide](NEW_EMBODIMENT.md) describes how to register a robot's camera, state, and action interface. Its 8-D arm example illustrates the required code changes; it is not a G1 policy or a reported robot evaluation.
