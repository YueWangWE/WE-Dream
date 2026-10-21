# G1 SONIC finetuning

> **Deployment-team review required:** the following records the current data mapping and code. Confirm recording fields, neck signs, camera preprocessing and control interfaces before a real-robot release.

## Processed example dataset

Download the [processed G1 data](DATA.md#g1-real-robot-data) and a [WE-Dream pretrained model](CHECKPOINTS.md#we-dream-pretrained-models). The default data root is `data/g1_sonic_lerobot_we-dream-release/`, containing `meta/`, `data/` and `videos/`.

> **Data:** neck-enabled GEAR, 45-D state / 80-D action. Keep the supplied normalization metadata; see [dataset layout](DATA.md#dataset-layout).

After installing the [training environment](ENVIRONMENT.md#h100-training) and downloading the [base model files](CHECKPOINTS.md#base-model-files):

```bash
conda activate we-dream-train
python examples/read_prepared_dataset.py --root data/g1_sonic_lerobot_we-dream-release --state-dim 45 --action-dim 80
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-2kh \
  DRY_RUN=1 bash scripts/train/finetune_g1.sh
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-2kh \
  sbatch scripts/train/finetune_g1.sh
```

> **This command:** 1 node × 8 GPUs / ZeRO-3, initialized from `2kh` latent. Change `PRETRAINED_MODEL_PATH` or `G1_DATA_ROOT` as needed. The reader inspects a sample; `DRY_RUN=1` previews the launch.

> **Using our processed data?** Skip the recording-conversion section.

## Data contract (neck enabled)

| Vector | Slice | Contents |
|---|---|---|
| State, 45-D | `[0:29]` | Body qpos |
| | `[29:43]` | Left/right hand joints |
| | `[43:45]` | Neck `[yaw,pitch]`, radians |
| Action, 80-D | `[0:14]` | Left/right hand targets |
| | `[14:16]` | Neck `[yaw,pitch]`, radians |
| | `[16:80]` | SONIC token, 64-D |

Raw recording frames (before conversion) contain `states.qpos`, `states.hand_joints`, `states.neck`, `actions.hand_joints`, `actions.neck`, `actions.token`, and an `image` path under `color/`. `states.quat`, `actions.qpos` and the top-level `token` are not used as training action/state fields. Training uses absolute actions (`relative_action=false`), notwithstanding the historical YAML filename.

> The neck convention in the deployment guide is Pico-compatible: when combining recordings, its documented SlimeVR convention negates both **action** yaw and pitch; measured neck states are unchanged. The downstream motor sign configuration must agree. Confirm the actual recording convention before applying a sign change; directory names alone are not reliable. No automatic sign correction is performed here.

## Convert selected training recordings

```text
data/g1/raw/demonstration_example/episode_0/
  data.json
  color/frame_000000.jpg
  ...
```

```bash
python scripts/data/convert_g1_sonic_to_lerobot.py \
  --input-dir data/g1/raw --output-root data/g1_sonic_lerobot_we-dream-release \
  --include-neck --fps 30 --task-text "pour water" \
  --train-ratio 1 --val-ratio 0 --test-ratio 0 --shuffle-seed 42
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/g1_sonic_lerobot_we-dream-release --embodiment-tag g1_sonic_neck \
  --state-keys '{"qpos":[0,29],"hand_joints":[29,43],"neck":[43,45]}' \
  --action-keys '{"hand_joints":[0,14],"neck":[14,16],"token":[16,80]}' \
  --task-key annotation.task
python examples/read_prepared_dataset.py --root data/g1_sonic_lerobot_we-dream-release --state-dim 45 --action-dim 80
```

> `--fps` writes a regular timebase and controls video encoding; it does not synchronize or physically resample irregular recordings. Input images and state/action rows must already be aligned.

> `--shuffle-seed` mixes sessions before assigning episode IDs and records the mapping in `meta/episode_order.json`. This improves shard diversity and complements runtime shuffling.

For multiple tasks, convert each task to a separate root under `data/g1/tasks/`, with its correct `--task-text` and GEAR metadata, then merge:

```bash
python scripts/data/merge_lerobot_multitask.py \
  --input-root data/g1/tasks --output-root data/g1_sonic_lerobot_we-dream-release \
  --ordering stratified --seed 42 --video-mode copy --quantile-mode mixture-minmax
```

> The existing merge utility already supports stratified/random episode ordering before renumbering and preserves parquet/video correspondence. `mixture-minmax` preserves multi-root normalization bounds; `global` recomputes quantiles over the merged data.

## Finetune

```bash
conda activate we-dream-train
PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-2kh \
  sbatch scripts/train/finetune_g1.sh
```

> The default is **1 node × 8 GPUs with ZeRO-3**. The compiled FSDP2 recipe may run out of GPU memory on a single node.

Released pretrained models load directly. For weights from your own FSDP2 run, follow [checkpoint export](CHECKPOINTS.md#export-fsdp2-checkpoints-for-finetuning) first and point `PRETRAINED_MODEL_PATH` at the exported directory. Omit `PRETRAINED_MODEL_PATH` to initialize directly from the Wan base model files.

Only the defaults that differ from pretraining are listed here. See [command syntax](PRETRAIN.md#launch), [shared recipe parameters](PRETRAIN.md#recipe-parameters) and [resource/environment options](PRETRAIN.md#allocation-and-environment) for the remaining settings.

| Option | Finetuning default |
|---|---|
| `sbatch --nodes` / `--backend` | `1` / `zero3` (8 GPUs; global batch 32) |
| `MAX_STEPS` | `20000` |
| `LEARNING_RATE` / `WARMUP_RATIO` / `WEIGHT_DECAY` | `1e-5` / `0.05` / `1e-5` |
| `MAX_STATE_DIM` / `MAX_ACTION_DIM` | `45` / `80` |
| `G1_DATA_ROOT` | `data/g1_sonic_lerobot_we-dream-release` |
| `OUTPUT_DIR` | `checkpoints/we-dream-g1` |

> **Mixture and statistics:** one merged G1 root, weight 1, `balance_dataset_weights=false`. With `use_global_metadata=false`, all tasks share that root's statistics. Deployment uses the saved G1 metadata.

> **Author review required:** verify every launcher parameter and the downstream checkpoint choice. **Deployment review required:** conversion pads 672×376 images to 672×384, whereas the RTC neck client currently resizes to 672×384, while the ordinary client forwards the original image. Follow the [camera preprocessing checklist](RELEASE_REVIEW.md#camera-preprocessing-alignment) to verify the final data and robot paths before changing this behavior.
