# FastWAM G1 SONIC Baseline

This file is the internal baseline/runbook for training, eval, and Slurm-based checks. For the
external local real-world serving tutorial, use `baseline_realworld.md`. Replace
`/path/to/DreamZero-private` with the local path to this repo when running commands outside an
existing FastWAM shell.

This runbook wires FastWAM to the same 0422 G1 SONIC contract used by DreamZero:

- camera: single head RGB camera from raw `color/`
- state: 43 dims, `states.qpos[29] + states.hand_joints[14]`
- action: 78 dims, `actions.hand_joints[14] + actions.token[64]`
- horizon: 24 action steps, with 9 video frames from `num_frames=25` and `action_video_freq_ratio=3`
- image size: `[3, 192, 320]`

FastWAM uses `192x320` rather than DreamZero's `176x320` because Wan2.2 VAE downsamples spatial dimensions by 16 and the video DiT then applies a `2x2` latent patch. The input height/width therefore must be divisible by 32. `176x320` becomes latent `11x20`, which is invalid; `192x320` becomes latent `12x20`.

The prompt source of truth stays in the DreamZero repo root:

```bash
scripts/data/g1_sonic_multitask_mapping.json
```

FastWAM does not duplicate prompts. The raw dataset reads task text from the root mapping JSON; the converted LeRobot path is still supported as an optional fallback.

## Model And Cache Layout

FastWAM model files are centralized under:

```bash
$FASTWAM_CHECKPOINT_DIR
```

Current layout:

```text
$FASTWAM_CHECKPOINT_DIR/
  fastwam_release/
    robotwin_uncond_3cam_384.pt
    robotwin_uncond_3cam_384_dataset_stats.json
  Wan-AI/
    Wan2.2-TI2V-5B/
      diffusion_pytorch_model-*.safetensors
      models_t5_umt5-xxl-enc-bf16.pth
    Wan2.1-T2V-1.3B/
      google/umt5-xxl/
  ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
  hf_home/
```

Use the FastWAM env shim before FastWAM commands:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
```

This sets:

```bash
DIFFSYNTH_MODEL_BASE_PATH="$FASTWAM_CHECKPOINT_DIR"
HF_HOME="$FASTWAM_CHECKPOINT_DIR/hf_home"
HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
TRITON_CACHE_DIR="$FASTWAM_CHECKPOINT_DIR/cache/triton"
TORCH_HOME="$FASTWAM_CHECKPOINT_DIR/cache/torch"
XDG_CACHE_HOME="$FASTWAM_CHECKPOINT_DIR/cache/xdg"
```

## Files Added

- `src/fastwam/datasets/g1_sonic_raw_dataset.py`: raw 0422 JSON/JPG dataset, outputting the same FastWAM batch contract.
- `configs/data/g1_sonic_raw.yaml`: one-camera raw G1 SONIC dataset config.
- `configs/task/g1_sonic_raw_1cam_320x192_24a.yaml`: raw training task config.
- `configs/data/g1_sonic.yaml`: optional converted LeRobot `RobotVideoDataset` config.
- `configs/task/g1_sonic_1cam_320x192_24a.yaml`: optional converted training task config.
- `scripts/train_g1_sonic.sh`: train wrapper with raw/LeRobot dataset-root discovery and smoke-test mode.
- `scripts/fastwam_env.sh`: FastWAM-specific env shim that centralizes model/cache paths.
- `scripts/open_loop_g1_sonic.py`: open-loop action MSE evaluator for raw or converted data.
- `scripts/serve_g1_sonic_server.py`: local websocket server for the G1 SONIC real-world client.
- `scripts/run_g1_sonic_server.sh`: convenience launcher that wires `serve_g1_sonic_server.py` to a date-stamped per-chunk dump dir under `$FASTWAM_OUTPUT_DIR/server_dumps/`; live defaults use deterministic diffusion noise, lightweight dumps, and a small chunk-boundary blend.
- `scripts/smoke_g1_sonic_ws_client.py`: synthetic protocol smoke test for the websocket server.
- `scripts/raw_g1_sonic_ws_loopback_client.py`: local raw JSON/JPG dataset loopback client.
- `scripts/submit_g1_sonic_server_loopback_slurm.sh`: cluster-only helper for server loopback; not needed on robot.
- `src/fastwam/models/wan22/fastwam.py`: shape-aware checkpoint loading for released checkpoints with different action/state dimensions.

## Data

The primary baseline now uses raw 0422 directly:

```text
$FASTWAM_G1_SONIC_RAW_ROOT/
  pick_place_1/episode_*/data.json
  pick_place_1/episode_*/color/frame_*.jpg
  ...
```

The raw loader reads:

```text
state  = states.qpos[29] + states.hand_joints[14]
action = actions.hand_joints[14] + actions.token[64]
image  = color/*.jpg
task   = scripts/data/g1_sonic_multitask_mapping.json
```

Conversion to LeRobot format is optional. If you want to compare with the converted adapter, run this from the DreamZero repo root:

```bash
set -a
source .env
set +a

INPUT_ROOT="$FASTWAM_G1_SONIC_RAW_ROOT" \
OUTPUT_ROOT="$FASTWAM_G1_SONIC_DATA_ROOTS_DIR" \
MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON" \
TRAIN_RATIO=0.9 VAL_RATIO=0.1 TEST_RATIO=0.0 \
bash scripts/data/convert_g1_sonic_multitask.sh
```

For a quick conversion sanity check:

```bash
set -a
source .env
set +a

INPUT_ROOT="$FASTWAM_G1_SONIC_RAW_ROOT" \
OUTPUT_ROOT="${FASTWAM_G1_SONIC_DATA_ROOTS_DIR}_smoke" \
MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON" \
MAX_EPISODES=1 \
TRAIN_RATIO=0.9 VAL_RATIO=0.1 TEST_RATIO=0.0 \
bash scripts/data/convert_g1_sonic_multitask.sh
```

Expected optional converted layout:

```text
<OUTPUT_ROOT>/<task>/
  data/chunk-000/episode_000000.parquet
  videos/chunk-000/observation.images.head/episode_000000.mp4
  meta/info.json
  meta/tasks.jsonl
  meta/episodes.jsonl
  meta/stats.json
```

## FastWAM Setup

Use the upstream FastWAM `README.md` as the dependency reference, but for this G1 SONIC baseline
prefer the commands in this section. The main difference is that we use `uv` and
`scripts/fastwam_env.sh` to keep the virtualenv, Hugging Face cache, DiffSynth/Wan assets, Triton
cache, and wandb cache out of `$HOME` and under the project-controlled paths from the repo-level
`.env`.

Existing local uv env for this repo:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
```

Recreate it if needed:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
uv venv "$FASTWAM_UV_ENV" --python 3.10
UV_HTTP_TIMEOUT=120 uv pip install --python "$FASTWAM_UV_ENV/bin/python" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.7.1+cu128" "torchvision==0.22.1+cu128"
UV_HTTP_TIMEOUT=120 uv pip install --python "$FASTWAM_UV_ENV/bin/python" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -e .
```

Original FastWAM README equivalent:

```bash
cd baselines/FastWAM
pip install -e .
```

Download the released RobotWin FastWAM checkpoint:

```bash
source scripts/fastwam_env.sh
huggingface-cli download yuanty/fastwam \
  robotwin_uncond_3cam_384.pt \
  robotwin_uncond_3cam_384_dataset_stats.json \
  --local-dir "$FASTWAM_RELEASE_DIR"
```

Prepare the ActionDiT backbone initialized from Wan2.2:

```bash
source scripts/fastwam_env.sh

python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output "$FASTWAM_ACTION_DIT_BACKBONE" \
  --device cuda \
  --dtype bfloat16
```

## Text Embedding Cache

Generate text embeddings from the raw 0422 task mapping:

```bash
source scripts/fastwam_env.sh

python scripts/precompute_text_embeds.py \
  task=g1_sonic_raw_1cam_320x192_24a \
  model.redirect_common_files="$FASTWAM_REDIRECT_COMMON_FILES" \
  +overwrite=false
```

The cache is written to:

```bash
./data/text_embeds_cache/g1_sonic
```

If you want the converted LeRobot path instead, use:

```bash
python scripts/precompute_text_embeds.py \
  task=g1_sonic_1cam_320x192_24a \
  model.redirect_common_files="$FASTWAM_REDIRECT_COMMON_FILES" \
  "data.train.dataset_dirs=[/path/to/task1,/path/to/task2]" \
  "data.val.dataset_dirs=[/path/to/task1,/path/to/task2]" \
  +overwrite=false
```

## Alignment With DreamZero G1 SONIC

This FastWAM baseline intentionally matches `docs/G1_SONIC_GUIDE.md` on the important training contract:

- train mode: full finetune, not LoRA
- action/state contract: `action=78`, `state=43`
- single head camera at `192x320`
- 24-step action horizon

DreamZero's `scripts/train/g1_sonic_training.sh` uses `train_architecture=full`, `save_lora_only=false`, and Deepspeed ZeRO-3. FastWAM does not currently implement LoRA/PEFT adapters. Its trainer freezes the VAE/text-side modules and trains the FastWAM DiT/MoT branch plus the `proprio_encoder`, so this is the closest FastWAM-native full-finetune equivalent.

The wrapper enforces this explicitly:

```bash
FINETUNE_MODE=full
```

Any other value, including `FINETUNE_MODE=lora`, exits with an error.

FastWAM G1 SONIC is fixed to Deepspeed ZeRO-2:

```bash
DEEPSPEED_STAGE=2
```

Do not switch this baseline to ZeRO-1 or ZeRO-3. On this cluster, the stable ZeRO-2 path is CPU optimizer offload via `ZERO2_CONFIG_VARIANT=offload`, matching the working project6-style ZeRO-2 offload setup.

## Training

Raw smoke test:

```bash
<!-- Historical resource-allocation detail omitted. -->
```

Raw full finetune:

```bash
<!-- Historical resource-allocation detail omitted. -->
```

Useful overrides:

```bash
MAX_STEPS=10000 SAVE_EVERY=500 EVAL_EVERY=1000 BATCH_SIZE=2 NUM_WORKERS=8 bash scripts/train_g1_sonic.sh
<!-- Historical resource-allocation detail omitted. -->
DATA_ROOT=/path/to/one/task bash scripts/train_g1_sonic.sh
DATA_ROOTS=/path/task1:/path/task2 bash scripts/train_g1_sonic.sh
DATA_FORMAT=lerobot bash scripts/train_g1_sonic.sh
ZERO2_CONFIG_VARIANT=offload bash scripts/train_g1_sonic.sh
RESUME= bash scripts/train_g1_sonic.sh
```

The default run directory is:

```bash
./runs/g1_sonic_raw_1cam_320x192_24a/<timestamp>
```

Training writes `dataset_stats.json` into the run directory. The validation dataset reuses those stats.

## Checkpoint Loading

The released RobotWin checkpoint has a different action/state boundary from G1 SONIC. FastWAM now loads checkpoints shape-aware:

- matching MoT/video/action transformer weights are loaded
- mismatched action input/output layers are skipped
- mismatched `proprio_encoder` weights are skipped
- skipped/missing/unexpected key summaries are logged

This is expected when initializing G1 SONIC from `robotwin_uncond_3cam_384.pt`.

## Open-Loop Evaluation

For sharing an eval checkpoint with another machine or teammate, do not send the full DeepSpeed
`state/step_*` training-state directory unless they need to resume training. For eval, the minimal
FastWAM artifacts are:

- the `.pt` weights checkpoint, for example `checkpoints/weights/step_002300.pt`
- the matching `dataset_stats.json` from that same training run directory
- this FastWAM code/config state, plus the usual FastWAM model/cache setup from `scripts/fastwam_env.sh`
- the eval dataset and prompt mapping, usually raw 0422 plus `scripts/data/g1_sonic_multitask_mapping.json`

The `.pt` checkpoint is enough for model weights, but it is not enough by itself because G1 SONIC
state/action normalization comes from `dataset_stats.json`. Using RobotWin stats or stats from a
different run will make action MSE and denormalized SONIC actions wrong.

### Using The Shared Step 005300 Bundle

The Google Drive folder `Baselines_Jionghao/FastWAM` contains the eval bundle for the current
G1 SONIC baseline:

```text
step_005300.pt
dataset_stats.json
checksums.sha256
README_step_005300.txt
```

For environment setup, do not rely on the upstream README alone. Install the FastWAM package with
the `uv` commands in `FastWAM Setup` above, then always source `scripts/fastwam_env.sh` before eval
so Wan/HF/cache paths match this baseline.

After downloading that folder to a machine with this repo, point eval at the downloaded files:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

BUNDLE=/path/to/downloaded/Baselines_Jionghao/FastWAM
CKPT="$BUNDLE/step_005300.pt"
STATS="$BUNDLE/dataset_stats.json"
DATA_ROOT="$FASTWAM_G1_SONIC_RAW_ROOT"
MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON"
```

Optionally verify the downloaded files. The checksum file was generated from the original absolute
paths, so strip those paths before checking inside the downloaded bundle:

```bash
cd "$BUNDLE"
sed 's#.*/##' checksums.sha256 | sha256sum -c -
```

Then run either independent-window eval or sequential eval with the commands below. The bundle does
not include raw 0422 data or Wan model assets; those must already exist locally, be copied from the
training machine, or be downloaded by the normal FastWAM setup.

Given a checkpoint and stats file:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

CKPT=/path/to/checkpoints/weights/step_XXXXXX.pt
STATS=/path/to/run_dir/dataset_stats.json
DATA_ROOT="$FASTWAM_G1_SONIC_RAW_ROOT"
MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON"
```

Evaluate independent open-loop windows:

```bash
python scripts/open_loop_g1_sonic.py \
  --checkpoint "$CKPT" \
  --data-format raw \
  --dataset-roots-dir "$DATA_ROOT" \
  --task-mapping-json "$MAPPING_JSON" \
  --dataset-stats "$STATS" \
  --device cuda:0 \
  --num-samples 200 \
  --output-dir ./evaluate_results/g1_sonic_open_loop
```

FastWAM inference is action-chunk inference. The training window uses 25 raw timesteps, 9 video frames, and 24 actions, but `infer_action(...)` itself takes the current head RGB frame, current 43-dim state, and prompt, then predicts a `[24, 78]` SONIC action chunk. Inside each policy call, FastWAM pre-fills the video branch K/V cache and denoises the action branch against that cache.

For deployment-style offline testing, use sequential mode:

```bash
python scripts/open_loop_g1_sonic.py \
  --eval-mode sequential \
  --checkpoint "$CKPT" \
  --data-format raw \
  --dataset-roots-dir "$DATA_ROOT" \
  --task-mapping-json "$MAPPING_JSON" \
  --dataset-stats "$STATS" \
  --device cuda:0 \
  --rollout-episodes 1 \
  --rollout-steps 20 \
  --loop-stride 1 \
  --exec-index 0 \
  --output-dir ./evaluate_results/g1_sonic_receding_loop
```

The evaluator denormalizes the 78-dim action and reports:

- overall MSE
- `hand_joints` MSE over dims `[0:14]`
- `token` MSE over dims `[14:78]`
- per-dim MSE
- sequential mode also reports executed-action MSE for `pred_chunk[exec_index]`

## Internal Slurm Workflow

This section is for our own cluster workflow: quick eval jobs, server loopback jobs, and regression
checks on the shared filesystem.

### Eval Smoke

```bash
SLURM_ACCOUNT_NAME=prj-02-spatial-intelligence \
SLURM_QOS_NAME=scavenger \
TIME_LIMIT=00:30:00 \
CHECKPOINT=/path/to/checkpoints/weights/step_XXXXXX.pt \
DATASET_STATS=/path/to/dataset_stats.json \
DATASET_ROOTS_DIR="$FASTWAM_G1_SONIC_RAW_ROOT" \
TASK_MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON" \
EVAL_MODE=sequential \
ROLLOUT_EPISODES=1 \
ROLLOUT_STEPS=3 \
NUM_INFERENCE_STEPS=5 \
bash scripts/submit_g1_sonic_eval_slurm.sh
```

### Server Loopback Smoke

This starts the FastWAM server, runs a synthetic websocket request, and then runs a dataset
loopback. If converted LeRobot mp4s are absent, it falls back to raw 0422 `data.json` plus
`color/frame_*.jpg`.

```bash
CHECKPOINT=/path/to/step_XXXXXX.pt \
DATASET_STATS=/path/to/dataset_stats.json \
PROMPT="pick up the object and place it" \
NUM_INFERENCE_STEPS=5 \
NUM_CHUNKS=2 \
bash scripts/submit_g1_sonic_server_loopback_slurm.sh
```

For the known-good step 5300 bundle:

```bash
DREAMZERO_ROOT=/path/to/DreamZero-private \
<!-- Historical resource-allocation detail omitted. -->
PROMPT="pick up the object and place it" \
NUM_INFERENCE_STEPS=5 \
NUM_CHUNKS=2 \
bash scripts/submit_g1_sonic_server_loopback_slurm.sh
```

Expected validated result for `step_005300.pt`: synthetic action shape `[24, 78]`, finite
`float32`, raw loopback latency around `0.26s` per warmed chunk, and job exit code `0:0`.

### Text Cache And Shareable Artifacts

The precomputed text embeddings under `data/text_embeds_cache/g1_sonic/` are required for the
current training path. Training sets `model.load_text_encoder=false`, so the dataset must provide
cached `context/context_mask` tensors for each prompt. Rebuild them with:

```bash
python scripts/precompute_text_embeds.py \
  task=g1_sonic_raw_1cam_320x192_24a \
  +overwrite=false
```

The current open-loop evaluator does not need this cache. `scripts/open_loop_g1_sonic.py` overrides
`model.load_text_encoder=true` and encodes the prompt online before calling `infer_action(...)`.
That means eval needs the Wan text assets instead of the small text-cache files.

For checkpoint sharing, the artifacts that are not suitable for git and may need separate transfer are:

- required for eval: the fine-tuned `.pt` weights checkpoint and the matching `dataset_stats.json`
- required for offline raw-dataset eval: the raw 0422 dataset, unless the evaluator already has it
- required for prompt-based eval without network downloads: Wan VAE, Wan text encoder, and UMT5 tokenizer files under `checkpoints/Wan-AI/`
- optional for eval: `data/text_embeds_cache/g1_sonic/`; useful only if using a context-cache inference path instead of prompt encoding
- not required for eval: DeepSpeed `checkpoints/state/step_*` directories, release `fastwam_release/` checkpoints, `ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt`, `.uv_fastwam/`, `runs/`, logs, and cache directories

The uploaded Google Drive eval bundle currently contains the fine-tuned `.pt`, matching
`dataset_stats.json`, checksums, and a short README. A teammate with the repo, raw data, and Wan
assets can run eval from that bundle.

Outputs:

```text
<output-dir>/mse.txt
<output-dir>/all_action_dims.png
<output-dir>/pred_chunks.npy        # [N, 24, 78]
<output-dir>/gt_chunks.npy          # [N, 24, 78]
<output-dir>/pred_actions.npy       # [N, 78], deployment-style executed action
<output-dir>/gt_actions.npy         # [N, 78]
<output-dir>/sonic_actions.jsonl    # JSONL with hand_joints/token split
<output-dir>/executed_mse.txt       # sequential mode
<output-dir>/executed_action_dims.png
```

## Sanity Checklist

Data:

```bash
test -f "$FASTWAM_G1_SONIC_RAW_ROOT/pick_place_1/episode_0/data.json"
test -f "$FASTWAM_G1_SONIC_RAW_ROOT/pick_place_1/episode_0/color/frame_000000.jpg"
```

Expected sample shapes after `G1SonicRawDataset` preprocessing:

```text
video:   [3, 9, 192, 320]
action:  [24, 78]
proprio: [24, 43]
```

Checkpoint:

```bash
<!-- Historical resource-allocation detail omitted. -->
```

The loader should skip only shape-mismatched action/proprio boundary layers and continue.

Inference:

```bash
python scripts/open_loop_g1_sonic.py \
  --checkpoint ./runs/g1_sonic_raw_1cam_320x192_24a/<run_id>/checkpoints/weights/step_000002.pt \
  --data-format raw \
  --dataset-root "$FASTWAM_G1_SONIC_RAW_ROOT/pick_place_1" \
  --task-mapping-json "$FASTWAM_G1_SONIC_MAPPING_JSON" \
  --dataset-stats ./runs/g1_sonic_raw_1cam_320x192_24a/<run_id>/dataset_stats.json \
  --device cuda:0 \
  --num-samples 1 \
  --output-dir ./evaluate_results/g1_sonic_open_loop_smoke
```

## FAQ

Missing text cache:

```text
Missing text embedding cache: ...
```

Run:

```bash
python scripts/precompute_text_embeds.py \
  task=g1_sonic_raw_1cam_320x192_24a \
  model.redirect_common_files="$FASTWAM_REDIRECT_COMMON_FILES" \
  +overwrite=false
```

Checkpoint shape mismatch:

This is expected for G1 SONIC. The loader should log skipped keys and continue. A hard crash means the checkpoint payload format is not the FastWAM `mot` checkpoint format or a non-boundary layer changed shape.

Dataset stats not found:

Use the `dataset_stats.json` from the training run directory, not `robotwin_uncond_3cam_384_dataset_stats.json`, for G1 SONIC open-loop evaluation.

Out of memory:

Start with:

```bash
<!-- Historical resource-allocation detail omitted. -->
```

Then scale batch size and GPUs back up after the pipeline is confirmed.
