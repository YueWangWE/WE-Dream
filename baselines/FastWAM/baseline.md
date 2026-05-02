# FastWAM G1 SONIC Baseline

This page describes the FastWAM G1 SONIC baseline for data, training, open-loop evaluation, and
local serving. It is an overview and usage guide, not an experiment log.

For robot-facing local serving instructions, use `baseline_realworld.md`.

## Contract

FastWAM uses the same 0422 G1 SONIC data/action contract as DreamZero:

```text
camera: single head RGB camera from raw color/
state:  states.qpos[29] + states.hand_joints[14] = 43 dims
action: actions.hand_joints[14] + actions.token[64] = 78 dims
horizon: 24 action steps
image: 3 x 192 x 320
```

`192x320` is used because the Wan VAE and video DiT require dimensions divisible by 32. DreamZero's
`176x320` shape is not valid for this FastWAM path.

Prompt text comes from the DreamZero mapping:

```text
scripts/data/g1_sonic_multitask_mapping.json
```

## Environment

Use the FastWAM env shim before running FastWAM commands:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
```

The shim centralizes model assets and caches under project-controlled paths:

```text
FASTWAM_CHECKPOINT_DIR
FASTWAM_UV_ENV
DIFFSYNTH_MODEL_BASE_PATH
HF_HOME
HUGGINGFACE_HUB_CACHE
TRITON_CACHE_DIR
TORCH_HOME
XDG_CACHE_HOME
WANDB_DIR
```

Create or refresh the uv environment:

```bash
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

## Model Assets

Expected local model/cache layout:

```text
$FASTWAM_CHECKPOINT_DIR/
  fastwam_release/
    robotwin_uncond_3cam_384.pt
    robotwin_uncond_3cam_384_dataset_stats.json
  Wan-AI/
    Wan2.2-TI2V-5B/
    Wan2.1-T2V-1.3B/
  ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
  hf_home/
  cache/
```

Download the released RobotWin checkpoint if needed:

```bash
source scripts/fastwam_env.sh
huggingface-cli download yuanty/fastwam \
  robotwin_uncond_3cam_384.pt \
  robotwin_uncond_3cam_384_dataset_stats.json \
  --local-dir "$FASTWAM_RELEASE_DIR"
```

Prepare the ActionDiT backbone:

```bash
source scripts/fastwam_env.sh
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output "$FASTWAM_ACTION_DIT_BACKBONE" \
  --device cuda \
  --dtype bfloat16
```

## Data

Primary data path:

```text
$FASTWAM_G1_SONIC_RAW_ROOT/
  pick_place_1/episode_*/data.json
  pick_place_1/episode_*/color/frame_*.jpg
  pour_water_3/episode_*/data.json
  ...
```

The raw dataset loader reads:

```text
state  = states.qpos[29] + states.hand_joints[14]
action = actions.hand_joints[14] + actions.token[64]
image  = color/*.jpg
task   = scripts/data/g1_sonic_multitask_mapping.json
```

Optional LeRobot conversion:

```bash
cd /path/to/DreamZero-private
set -a
source .env
set +a

INPUT_ROOT="$FASTWAM_G1_SONIC_RAW_ROOT" \
OUTPUT_ROOT="$FASTWAM_G1_SONIC_DATA_ROOTS_DIR" \
MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON" \
TRAIN_RATIO=0.9 VAL_RATIO=0.1 TEST_RATIO=0.0 \
bash scripts/data/convert_g1_sonic_multitask.sh
```

## Key FastWAM Files

```text
configs/data/g1_sonic_raw.yaml
configs/task/g1_sonic_raw_1cam_320x192_24a.yaml
src/fastwam/datasets/g1_sonic_raw_dataset.py
scripts/train_g1_sonic.sh
scripts/open_loop_g1_sonic.py
scripts/serve_g1_sonic_server.py
scripts/run_g1_sonic_server.sh
scripts/smoke_g1_sonic_ws_client.py
scripts/raw_g1_sonic_ws_loopback_client.py
src/fastwam/models/wan22/fastwam.py
```

## Text Embeddings

Precompute text embeddings from the task mapping:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

python scripts/precompute_text_embeds.py \
  task=g1_sonic_raw_1cam_320x192_24a \
  model.redirect_common_files="$FASTWAM_REDIRECT_COMMON_FILES" \
  +overwrite=false
```

## Training

Smoke test:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

SMOKE_TEST=1 bash scripts/train_g1_sonic.sh
```

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/train_g1_sonic.sh
```

Useful training environment variables:

```text
FASTWAM_G1_SONIC_RAW_ROOT=/path/to/RealWorld/0422
FASTWAM_G1_SONIC_MAPPING_JSON=/path/to/DreamZero-private/scripts/data/g1_sonic_multitask_mapping.json
FASTWAM_ACTION_DIT_BACKBONE=/path/to/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
WANDB_MODE=online|offline|disabled
```

Training writes checkpoints and `dataset_stats.json` into the run directory. Always pair a serving
checkpoint with the `dataset_stats.json` from the same run.

## Open-Loop Evaluation

Evaluate a checkpoint on raw 0422 data:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

python scripts/open_loop_g1_sonic.py \
  --checkpoint /path/to/run/checkpoints/weights/step_017000.pt \
  --dataset-stats /path/to/run/dataset_stats.json \
  --dataset-roots-dir "$FASTWAM_G1_SONIC_RAW_ROOT" \
  --task-mapping-json "$FASTWAM_G1_SONIC_MAPPING_JSON" \
  --task-name pour_water_3 \
  --episode-index 0 \
  --num-chunks 10 \
  --prompt "grasp the silver bottle and pour water into the kettle" \
  --device cuda:0 \
  --mixed-precision bf16 \
  --num-inference-steps 5 \
  --seed 0 \
  --rand-device cuda:0 \
  --output-dir docs/tmp/open_loop_g1_sonic_eval
```

Key metrics:

```text
action MSE
hand_joints MSE
token MSE
first-step MSE
boundary continuous L2
boundary FSQ-token L2
```

## Local Serving

Start the websocket server:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

export CKPT=/path/to/run/checkpoints/weights/step_017000.pt
export STATS=/path/to/run/dataset_stats.json
export PROMPT="grasp the silver bottle and pour water into the kettle"

bash scripts/run_g1_sonic_server.sh
```

Server response shape:

```text
float32[24,78]
```

Run a protocol smoke:

```bash
python scripts/smoke_g1_sonic_ws_client.py \
  --host localhost \
  --port 5000 \
  --prompt "$PROMPT"
```

Run raw dataset loopback:

```bash
python scripts/raw_g1_sonic_ws_loopback_client.py \
  --host localhost \
  --port 5000 \
  --dataset-roots-dir "$FASTWAM_G1_SONIC_RAW_ROOT" \
  --task-mapping-json "$FASTWAM_G1_SONIC_MAPPING_JSON" \
  --task-name pour_water_3 \
  --episode-index 0 \
  --num-chunks 3 \
  --prompt "$PROMPT"
```

## Serving Continuity Options

Default non-RTC serving uses deterministic diffusion and a small output boundary blend:

```text
SEED=0
SMOOTH_BOUNDARY_STEPS=4
```

Experimental RTC serving:

```bash
ENABLE_RTC=1 \
RTC_PREDICTION_HORIZON=24 \
RTC_NUM_INFERENCE_STEPS=8 \
SMOOTH_BOUNDARY_STEPS=4 \
ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1 \
bash scripts/run_g1_sonic_server.sh
```

RTC first chunk remains baseline-safe (`H=24`, `NUM_INFERENCE_STEPS`). RTC hard-prefix continuity is
used only after a previous normalized action chunk exists. `RTC_PREDICTION_HORIZON=30` is available
only as an ablation.

## Local Trace Output

The launcher records under a Liang-style directory by default:

```text
<dirname(CKPT)>/real_world_eval_gen_<DATE_SUFFIX>_<EVAL_INDEX>/<basename(CKPT)>/
```

Set `OUTPUT_DIR=none` to disable local recording.

Session contents:

```text
session_<MM_DD_HH_MM_SS>_<session-prefix>/
  requests.jsonl
  actions.npy
  input_video.mp4
  chunk_000000/
    input_images.npy
    input_*.png
    instruction.txt
    state.npz
    action.npy
```

FastWAM action-only serving records input/action traces. It does not decode or save predicted video.

## Real-World Client

Use the FastWAM-specific client in the GR00T repo:

```text
/scratch/project/prj-02-spatial-intelligence/jwang/code/GR00T-WholeBodyControl/g1_sonic_fastwam_client.py
```

Live client command:

```bash
cd /path/to/GR00T-WholeBodyControl
GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT"
```

RTC client command:

```bash
GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT" \
  --enable-rtc-prefetch \
  --rtc-prefetch-step 15 \
  --rtc-prefetch-timeout-sec 1.0
```

The client waits for a valid first chunk before WBC start, can replace the WBC default hand sentinel
with the dataset-initial hand fallback for startup policy inference, limits that replacement to one
use by default, and sends continuous record-only camera frames for local input video traces.

## Checkpoint Bundle

For sharing a trained run, include:

```text
checkpoints/weights/step_XXXXX.pt
dataset_stats.json
```

The receiving machine must already have the repo, raw data if running dataset eval, and Wan/FastWAM
model assets.
