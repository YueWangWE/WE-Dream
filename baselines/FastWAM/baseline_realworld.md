# FastWAM G1 SONIC Real-World Serving

This page describes the FastWAM real-world serving setup for G1 SONIC. It is an overview and usage
guide, not an experiment log.

Replace these paths with the local paths on your machine:

```text
/path/to/DreamZero-private
/path/to/GR00T-WholeBodyControl
```

## Overview

FastWAM serves a websocket policy that follows the G1 SONIC action contract:

```text
request:
  observation/head        uint8[H,W,3] or uint8[T,H,W,3] RGB
  observation/qpos        float[29]
  observation/hand_joints float[14]
  prompt                  str
  session_id              str

optional request fields:
  recording/head          uint8[T,H,W,3] RGB, saved only for local video trace
  rtc_prefetch            bool
  rtc_exec_steps          int
  rtc_request_step        int
  rtc_client_elapsed_ticks int

response:
  float32[24,78] = hand_joints[14] + token[64]
```

The server runs in this repo:

```text
baselines/FastWAM/scripts/serve_g1_sonic_server.py
baselines/FastWAM/scripts/run_g1_sonic_server.sh
```

The robot-side FastWAM client is a separate file in the GR00T repo:

```text
/scratch/project/prj-02-spatial-intelligence/jwang/code/GR00T-WholeBodyControl/g1_sonic_fastwam_client.py
```

Do not modify the original GR00T `g1_sonic_client.py` for FastWAM testing.

## Design

- The server loads a fine-tuned FastWAM checkpoint and the matching `dataset_stats.json`.
- Image preprocessing, state normalization, and action denormalization match
  `scripts/open_loop_g1_sonic.py`.
- Prompt embeddings are cached inside the server process.
- The server returns continuous denormalized actions and does not FSQ-quantize tokens.
- `SEED=0` is the live default to reduce request-to-request diffusion noise. Set `SEED=none` only
  when intentionally testing stochastic action sampling.
- Boundary smoothing is on by default when RTC is off: `SMOOTH_BOUNDARY_STEPS=4`.
- RTC is experimental and off by default. Enable it with `ENABLE_RTC=1`.
- RTC first chunk is baseline-safe: after reset/session change, the first policy chunk uses
  `H=24` and `NUM_INFERENCE_STEPS`, with `rtc_active=false`.
- RTC later chunks use hard-prefix continuity from the previous normalized action chunk. If output
  boundary smoothing is explicitly combined with RTC, the server re-normalizes the returned action
  before storing RTC history so the next RTC condition matches the action stream sent to the client.
  The live default is `RTC_PREDICTION_HORIZON=24`; `30` is an explicit ablation.
- The client waits for the first valid FastWAM chunk before sending WBC start by default.
- The client can replace the WBC default/fallback hand sentinel with the 0422 dataset-initial hand
  fallback before policy requests. That fallback is the 14-dim zero vector and is limited to startup
  by `--max-invalid-hand-state-fallbacks 1` by default.
- The client can send continuous record-only frames through `recording/head`; these frames are saved
  into `input_video.mp4` and do not affect inference.

## Files Needed

Use a checkpoint and stats file from the same training run:

```bash
export CKPT=/path/to/run/checkpoints/weights/step_017000.pt
export STATS=/path/to/run/dataset_stats.json
export PROMPT="grasp the silver bottle and pour water into the kettle"
```

The serving machine also needs the FastWAM Wan assets under:

```text
$FASTWAM_CHECKPOINT_DIR/Wan-AI/
```

## Environment

On the GPU/server machine:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
uv pip install --python "$FASTWAM_UV_ENV/bin/python" -e .
```

Dependency smoke:

```bash
python - <<'PY'
import fastwam
import websockets
import msgpack_numpy
import openpi_client
import cv2
print("FastWAM real-world deps OK")
PY
```

If you run the external GR00T FastWAM client from this same uv environment, install the client-side
extras:

```bash
uv pip install --python "$FASTWAM_UV_ENV/bin/python" pyzmq onnxruntime scipy
```

## Start Server

Default serving:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

export CKPT=/path/to/run/checkpoints/weights/step_017000.pt
export STATS=/path/to/run/dataset_stats.json
export PROMPT="grasp the silver bottle and pour water into the kettle"

bash scripts/run_g1_sonic_server.sh
```

Useful server environment variables:

```text
HOST=0.0.0.0
PORT=5000
DEVICE=cuda:0
NUM_INFERENCE_STEPS=5
MIXED_PRECISION=bf16
SEED=0
SMOOTH_BOUNDARY_STEPS=4
DUMP_IMAGES=1
DUMP_SESSION_VIDEO=1
DUMP_VIDEO_FPS=5
OUTPUT_DIR=<checkpoint-parent>/real_world_eval_gen_<YYYYMMDD>_<EVAL_INDEX>/<checkpoint-name>
```

`OUTPUT_DIR=none` disables local recording. A relative `OUTPUT_DIR` is resolved against the caller's
current working directory.

## RTC Server Mode

Recommended RTC live starting point:

```bash
ENABLE_RTC=1 \
RTC_PREDICTION_HORIZON=24 \
RTC_NUM_INFERENCE_STEPS=8 \
SMOOTH_BOUNDARY_STEPS=4 \
ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1 \
DUMP_IMAGES=0 \
bash scripts/run_g1_sonic_server.sh
```

RTC defaults:

```text
RTC_PREDICTION_HORIZON=24
RTC_MIN_EXEC_HORIZON=15
RTC_DELAY_BUFFER_SIZE=6
RTC_INIT_DELAY=6
RTC_MAX_DELAY=8
RTC_CONTROL_HZ=30
RTC_NUM_INFERENCE_STEPS=8
RTC_RESET_IDLE_SEC=30
```

Use `RTC_PREDICTION_HORIZON=30` only as a Psi-style horizon ablation.

## Start Client

Run from the GR00T repo on the robot/client machine:

```bash
cd /path/to/GR00T-WholeBodyControl
export PROMPT="grasp the silver bottle and pour water into the kettle"

GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT"
```

Dry run without WBC start/stop/token publishing:

```bash
GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT" \
  --dry-run \
  --max-chunks 3
```

RTC prefetch client mode:

```bash
GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT" \
  --enable-rtc-prefetch \
  --rtc-prefetch-step 15 \
  --rtc-prefetch-timeout-sec 1.0
```

Important client defaults:

```text
--first-chunk-sanity block
--start-after-first-chunk
--require-valid-hand-state
--invalid-hand-state-fallback dataset_initial
--max-invalid-hand-state-fallbacks 1
--send-recording-frames
```

Disable hand fallback only for debugging:

```bash
--invalid-hand-state-fallback none
```

Use a custom fallback only if you have a measured neutral hand vector:

```bash
--invalid-hand-state-fallback custom \
--hand-state-fallback-values "v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13"
```

## Local Recording Layout

By default, the wrapper writes session traces under:

```text
<dirname(CKPT)>/real_world_eval_gen_<DATE_SUFFIX>_<EVAL_INDEX>/<basename(CKPT)>/
```

Each session directory contains:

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
    action_raw.npy
    action_fsq.npy
    action_norm.npy
```

When the client sends `recording/head`, chunk directories may also contain:

```text
recording_images.npy
recording_*.png
```

`input_video.mp4` is written on reset/session change/server exit. FastWAM action-only serving does
not produce Liang-style `pred_video.mp4` or `side_by_side.mp4`.

## Server Smoke Tests

Synthetic websocket smoke:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

python scripts/smoke_g1_sonic_ws_client.py \
  --host localhost \
  --port 5000 \
  --prompt "$PROMPT"
```

Raw-dataset loopback, if raw 0422 data is available:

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

## Logs To Watch

Server `requests.jsonl`:

```text
elapsed_s
action_min/action_max
first_hand_delta_l2
boundary_fsq_l2
rtc_active
rtc_exec_steps
rtc_prefix_steps
prediction_horizon_used
num_inference_steps_used
recording_frame_count
```

Client stdout:

```text
first chunk sanity
invalid hand fallback count
prefetch start step
handoff index
ready_before_boundary
freeze ticks
```

## Troubleshooting

- If first chunk is way off, check `state.hand_joints` and `first_hand_delta_l2`; the WBC fallback
  hand sentinel should be replaced by the client fallback before policy inference.
- If `input_video.mp4` is sparse, keep `--send-recording-frames` enabled on the client.
- If RTC stalls, keep `--rtc-prefetch-timeout-sec 1.0` enabled and watch freeze tick logs.
- If actions look numerically wrong across all modes, verify `CKPT` and `STATS` are from the same
  training run. Set `STRICT_STATS_MATCH=1` for a fail-fast check when the checkpoint-run stats file
  is available.
