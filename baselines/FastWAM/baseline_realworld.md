# FastWAM G1 SONIC Real-World Local Tutorial

This document is for running the shared FastWAM G1 SONIC baseline on a local GPU machine and a
G1 SONIC robot/client machine. It assumes you only want to use the released checkpoint for serving
and robot testing. Replace `/path/to/DreamZero-private` and
`/path/to/GR00T-WholeBodyControl` with the local paths to those repos.

## Protocol

FastWAM serves the same lightweight websocket protocol used by the G1 SONIC client:

```text
request:
  observation/head        uint8[H,W,3] or uint8[T,H,W,3] RGB
  observation/qpos        float[29]
  observation/hand_joints float[14]
  prompt                  str
  session_id              str

response:
  float32[24,78] = hand_joints[14] + token[64]
```

For robot testing, run the FastWAM server on the machine with the GPU, then point the GR00T G1
SONIC client at that host.

## Implementation Notes

- FastWAM serving lives in `scripts/serve_g1_sonic_server.py`.
- The server loads the fine-tuned `.pt` weights checkpoint and its matching `dataset_stats.json`.
- The server reuses the same config/model/processor path as `scripts/open_loop_g1_sonic.py`.
- Image preprocessing, state normalization, and action denormalization match open-loop eval.
- The server returns denormalized continuous SONIC actions; it does not FSQ-quantize tokens.
- Prompt embeddings are cached per prompt inside the server process.
- Current server-side changes relative to the first baseline are all in
  `baselines/FastWAM/scripts/serve_g1_sonic_server.py` and
  `baselines/FastWAM/scripts/run_g1_sonic_server.sh`.
- The external FastWAM GR00T client lives at
  `/scratch/project/prj-02-spatial-intelligence/jwang/code/GR00T-WholeBodyControl/g1_sonic_fastwam_client.py`.
  It supports `GR00T_ROOT`, `--dry-run`, `--max-chunks`, and experimental RTC prefetch with
  `--enable-rtc-prefetch --rtc-prefetch-step 15`.
- `--warmup-prompt` plus `--warmup-calls` runs zero-observation inferences before accepting
  websocket clients, so the first robot request does not pay prompt-encoding and first-CUDA-path
  latency.
- The launcher uses `SEED=0` by default so each request starts from the same diffusion latent noise.
  Set `SEED=none` only when intentionally testing stochastic per-request actions.
- The launcher uses `SMOOTH_BOUNDARY_STEPS=4` by default when RTC is off. This blends the first few
  actions of each new chunk toward the previous chunk tail, which is a FastWAM-side substitute for
  the stateful causal continuity in `scripts/serve/g1_sonic_server_liang.py`.
- Experimental inference-only RTC is available, but off by default. Enable it with `ENABLE_RTC=1`.
  RTC internally predicts 30 normalized actions, returns the first 24 actions for WBC compatibility,
  and hard-clamps a prefix of the new normalized action chunk to the shifted previous chunk.
- RTC and boundary smoothing are rejected together unless explicitly allowed. To test the current
  best replay-smoothness mode, set
  `ENABLE_RTC=1 SMOOTH_BOUNDARY_STEPS=4 ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1`.
- The server logs `boundary_raw_l2` and `boundary_smoothed_l2` into each session's `requests.jsonl`
  when boundary smoothing applies.
- The server also logs `boundary_cont_l2`, `boundary_fsq_l2`, and RTC fields such as `rtc_active`,
  `rtc_exec_steps`, `rtc_prefix_steps`, `rtc_delay_buffer`, and `rtc_reset_reason`.
- Local saving follows the Liang server layout as closely as the FastWAM action-only path allows:
  `session_<time>_<id>/chunk_000000/` contains `input_images.npy`, optional `input_*.png`,
  `instruction.txt`, `state.npz`, and `action.npy`; reset/session-change/server-exit flushes
  session-level `actions.npy` and `input_video.mp4`. If the client sends a multi-frame
  `uint8[T,H,W,3]` image stack, `input_images.npy` and `input_*.png` preserve all request frames.
- FastWAM action-only serving does not produce decoded video predictions, so Liang's
  `pred_video.mp4` and `side_by_side.mp4` are not available in this path.
- The wrapper enables `DUMP_IMAGES=1` and `DUMP_SESSION_VIDEO=1` by default to match Liang-style
  local recording. For latency-critical live tests, set `DUMP_IMAGES=0`; set
  `DUMP_SESSION_VIDEO=0` if reset-time MP4 encoding is also too slow.
- The original GR00T `g1_sonic_client.py` is left unchanged.
- FastWAM uses a separate `g1_sonic_fastwam_client.py` copy in the GR00T repo.
- `--dry-run --max-chunks N` queries camera/state/server without sending WBC start/stop/token
  messages.
- `docs/tmp/g1_sonic_fake_robot_feeds.py` is only a local no-robot test helper. It replays raw
  dataset images/state as fake RealSense and WBC feeds so the external GR00T dry-run client can be
  tested end to end.

## 1. Prepare Local Files

Download the Google Drive eval/serving bundle and identify:

```bash
export CKPT=/path/to/google_drive_bundle/step_005300.pt
export STATS=/path/to/google_drive_bundle/dataset_stats.json
export PROMPT="pick up the object and place it"
```

Set these variables again in each new terminal that runs a command below.

The checkpoint and stats must come from the same training run. For the current known-good bundle:

```text
<!-- Historical resource-allocation detail omitted. -->
  checkpoints/weights/step_005300.pt
  dataset_stats.json
```

The latest local connectivity test used:

```text
<!-- Historical resource-allocation detail omitted. -->
  checkpoints/weights/step_017000.pt
  dataset_stats.json
```

That test is summarized in:

```text
docs/tmp/2026-04-30_g1_sonic_latest_ckpt_server_client_test.md
```

The serving machine also needs the FastWAM Wan assets under `$FASTWAM_CHECKPOINT_DIR/Wan-AI/`.
Those are not inside the small Google Drive eval bundle unless they were copied separately.

## 2. Refresh The FastWAM Env

Run this after pulling the serving scripts because websocket serving adds small protocol
dependencies:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
uv pip install --python "$FASTWAM_UV_ENV/bin/python" -e .
```

Quick dependency smoke:

```bash
source "$FASTWAM_UV_ENV/bin/activate"
python - <<'PY'
import fastwam
import websockets
import msgpack_numpy
import openpi_client
import cv2
print("FastWAM real-world deps OK")
PY
```

If you want to run the external GR00T dry-run client from this same FastWAM uv environment, it also
needs the client-side imports used by `g1_sonic_fastwam_client.py`:

```bash
uv pip install --python "$FASTWAM_UV_ENV/bin/python" pyzmq onnxruntime scipy
```

On the robot/client machine these may already be installed in the GR00T environment.

## 3. Start The Local FastWAM Server

```bash
export DREAMZERO_ROOT=/path/to/DreamZero-private
cd "$DREAMZERO_ROOT/baselines/FastWAM"
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
export CKPT=/path/to/google_drive_bundle/step_005300.pt
export STATS=/path/to/google_drive_bundle/dataset_stats.json
export PROMPT="pick up the object and place it"

# Per-session dumps (input frames + action chunks + timing jsonl) land under
# $OUTPUT_DIR. Default follows scripts/serve/g1_sonic_server_liang.py:
#   <checkpoint-parent>/real_world_eval_gen_<YYYYMMDD>_<EVAL_INDEX>/<checkpoint-name>
# Pass OUTPUT_DIR=none to disable recording. The wrapper ignores .env OUTPUT_DIR unless
# OUTPUT_DIR is explicitly passed on the command line.
# For live testing, defaults are deterministic and boundary-smoothed when RTC is off:
#   SEED=0 SMOOTH_BOUNDARY_STEPS=4 DUMP_IMAGES=1 DUMP_SESSION_VIDEO=1 DUMP_VIDEO_FPS=5
bash scripts/run_g1_sonic_server.sh
```

Recommended experimental RTC+smoothing mode:

```bash
ENABLE_RTC=1 \
SMOOTH_BOUNDARY_STEPS=4 \
ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1 \
RTC_NUM_INFERENCE_STEPS=8 \
bash scripts/run_g1_sonic_server.sh
```

RTC defaults are matched to Psi-0-style sonic serving as closely as possible without retraining:

```text
RTC_PREDICTION_HORIZON=30
RTC_MIN_EXEC_HORIZON=15
RTC_DELAY_BUFFER_SIZE=6
RTC_INIT_DELAY=6
RTC_MAX_DELAY=8
RTC_CONTROL_HZ=30
RTC_NUM_INFERENCE_STEPS=8
RTC_RESET_IDLE_SEC=30
```

If `ENABLE_RTC=1` and `SMOOTH_BOUNDARY_STEPS` is not set, the wrapper defaults smoothing to `0`.
Set `ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1` when intentionally testing the combined mode.

The wrapper above is just convenience; the equivalent direct invocation is:

```bash
PYTHONPATH="$DREAMZERO_ROOT:$PWD/src:${PYTHONPATH:-}" \
python scripts/serve_g1_sonic_server.py \
  --checkpoint "$CKPT" \
  --dataset-stats "$STATS" \
  --port 5000 \
  --device cuda:0 \
  --num-inference-steps 5 \
  --warmup-prompt "$PROMPT" \
  --warmup-calls 3 \
  --seed 0 \
  --rand-device cuda:0 \
  --smooth-boundary-steps 4 \
  --dump-every 1 \
  --dump-images \
  --dump-session-video \
  --dump-video-fps 5 \
  --output-dir "$(dirname "$CKPT")/real_world_eval_gen_$(date +%Y%m%d)_0/$(basename "$CKPT")"
```

Direct RTC+smoothing invocation adds:

```bash
  --enable-rtc \
  --rtc-prediction-horizon 30 \
  --rtc-min-exec-horizon 15 \
  --rtc-delay-buffer-size 6 \
  --rtc-init-delay 6 \
  --rtc-max-delay 8 \
  --rtc-control-hz 30 \
  --rtc-num-inference-steps 8 \
  --rtc-reset-idle-sec 30 \
  --smooth-boundary-steps 4 \
  --allow-rtc-with-boundary-smoothing
```

Keep this terminal running. A healthy startup ends with logs like:

```text
Ready: image=320x192 action_horizon=24 action_dim=78 device=cuda:0
Running warmup inference for prompt: ...
Warmup 3/3 finished in ...
Serving FastWAM G1 SONIC policy on ws://0.0.0.0:5000
```

Use the exact live-robot prompt for `--warmup-prompt`. If the robot will use a different task
prompt, restart or warm up with that prompt first.

## 4. Local Synthetic Protocol Smoke

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
export PROMPT="pick up the object and place it"

python scripts/smoke_g1_sonic_ws_client.py \
  --host localhost \
  --port 5000 \
  --prompt "$PROMPT"
```

Expected:

```text
"ok": true
"action_shape": [24, 78]
"action_dtype": "float32"
```

After warmup, the first external request should be well below the 0.8s action-chunk budget. In the
tested local-loopback equivalent, `num_inference_steps=5` gave about `0.27s` per chunk after warmup.

## 5. Optional Local Raw Dataset Loopback

If the raw 0422 data is available on the serving machine, this is the best no-robot check because
it sends real raw images/states through the same websocket protocol and compares against raw
actions:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
export PROMPT="pick up the object and place it"
RAW_DATASET_ROOTS_DIR="$FASTWAM_G1_SONIC_RAW_ROOT"
TASK_MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON"

python scripts/raw_g1_sonic_ws_loopback_client.py \
  --host localhost \
  --port 5000 \
  --dataset-roots-dir "$RAW_DATASET_ROOTS_DIR" \
  --task-mapping-json "$TASK_MAPPING_JSON" \
  --task-name pick_place_1 \
  --episode-index 0 \
  --num-chunks 2 \
  --prompt "$PROMPT"
```

Expected:

```text
"ok": true
"num_chunks": 2
"avg_elapsed_s": < 0.8
```

The current validated run with `step_005300.pt` produced raw loopback chunks around `0.26s` after
warmup. The exact L1/MSE will vary with prompt and checkpoint, but the action shape, finite values,
and latency budget should pass before going to the robot.

The latest local test with `step_017000.pt`, `NUM_INFERENCE_STEPS=5`, `SEED=0`, and
`SMOOTH_BOUNDARY_STEPS=4` produced 3 raw loopback chunks with average latency `0.223s`, average
MSE `0.001087`, and average token MSE `0.001071`.

The latest feature smoke with explicit `OUTPUT_DIR`, `ENABLE_RTC=1`, `SMOOTH_BOUNDARY_STEPS=4`,
`ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1`, and `RTC_NUM_INFERENCE_STEPS=8` verified 3 websocket chunks,
`[24,78]` action outputs, RTC activation after the first chunk, per-chunk files, session
`actions.npy`, and session `input_video.mp4`. A separate multi-frame request verified
`input_images.npy` shape `[4,480,640,3]` with four `input_*.png` files.

The latest controlled 3-chunk replay comparison used `step_017000.pt`, the same raw episode
(`pick_place_1/episode_0`), `NUM_INFERENCE_STEPS=8`, and prompt
`pick up the red box and pour water into the orange cup`.

| mode | chunk 1 FSQ boundary L2 | chunk 2 FSQ boundary L2 | note |
| --- | ---: | ---: | --- |
| baseline, no smoothing | `0.4103` | `0.4133` | independent chunks |
| smoothing only, 4 steps | `0.1572` | `0.1435` | current non-RTC default behavior |
| RTC only | `0.2177` | `0.2138` | better than no smoothing, worse than smoothing-only |
| RTC + smoothing, 4 steps | `0.0911` | `0.0916` | best boundary metric in this small replay smoke |

Interpret this table carefully: it is a short replay smoke, not a real-robot success criterion.
Still, it suggests the best live candidate is currently RTC+smoothing plus client prefetch.

## 6. GR00T Robot-Client Dry Run

Run this from the GR00T repo on the robot/client machine. `--dry-run` still reads camera/state and
queries the FastWAM websocket server, but it does not send WBC start/stop/token messages:

```bash
cd /path/to/GR00T-WholeBodyControl
export PROMPT="pick up the object and place it"

GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT" \
  --dry-run \
  --max-chunks 2
```

Experimental RTC prefetch dry run:

```bash
GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT" \
  --dry-run \
  --max-chunks 3 \
  --enable-rtc-prefetch \
  --rtc-prefetch-step 15
```

When `--enable-rtc-prefetch` is set, the client starts the next inference at action step 15 while
continuing to execute the current 24-step chunk. Prefetch requests send the latest RGB frame only
and include RTC metadata (`rtc_prefetch=true`, `rtc_exec_steps=15`, `rtc_request_step=15`, and the
previous client elapsed ticks when available). When the response arrives, the client switches into
the returned chunk at the elapsed-tick handoff index.

Use the FastWAM uv environment if the GR00T Python environment lacks `cv2`, `zmq`, or
`openpi_client`:

```bash
cd /path/to/DreamZero-private
source baselines/FastWAM/scripts/fastwam_env.sh
GR00T_ROOT=/path/to/GR00T-WholeBodyControl \
  "$FASTWAM_UV_ENV/bin/python" \
  /path/to/GR00T-WholeBodyControl/g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT" \
  --dry-run \
  --max-chunks 3 \
  --enable-rtc-prefetch \
  --rtc-prefetch-step 15
```

Use `<server-host>` as the GPU server IP if the server is on a different machine. If server and
client are on the same machine, use `localhost`.

Expected dry-run output should show chunk shapes and action ranges, then exit after `--max-chunks`:

```text
[DryRun] Chunk 1: shape=(24, 78), range=[...]
[DryRun] Chunk 2: shape=(24, 78), range=[...]
[DryRun] Reached max_chunks=2; stopping.
```

For the local no-robot dry run used in the latest connectivity test, start fake camera/state feeds
from the DreamZero repo first:

```bash
cd /path/to/DreamZero-private
source baselines/FastWAM/scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

python docs/tmp/g1_sonic_fake_robot_feeds.py \
  --episode-dir "$FASTWAM_G1_SONIC_RAW_ROOT/pick_place_1/episode_0" \
  --camera-host 127.0.0.1 \
  --camera-port 5558 \
  --wbc-host 127.0.0.1 \
  --wbc-port 5557 \
  --wbc-topic g1_debug
```

Then run `g1_sonic_fastwam_client.py --dry-run` with matching `--camera-host/--wbc-host`
`127.0.0.1`. In the latest local test, the external client received 3 chunks with total inference
times `0.363s`, `0.229s`, and `0.221s`.

The latest local RTC-prefetch dry run with fake feeds passed using:

```text
--dry-run --max-chunks 3 --enable-rtc-prefetch --rtc-prefetch-step 15
```

Observed client behavior:

- prefetch started at step 15
- prefetch inference time was about `0.31s`
- elapsed ticks were `10`
- handoff index was `10`
- the server logged `rtc_exec_steps=15`; first prefetch used `rtc_prefix_steps=6`

## 7. Live Robot

Only remove `--dry-run` after these pass:

- offline eval with the same checkpoint/stats
- local synthetic websocket smoke
- local raw dataset loopback, if raw data is available
- robot-client dry run with camera/state/server connected
- warm server latency comfortably below `0.8s` per 24-step chunk

For live robot execution, the client still quantizes `action[:,14:78]` to FSQ levels and publishes
Protocol v4 tokens to WBC. The FastWAM server returns denormalized continuous SONIC actions and does
not quantize them.

```bash
cd /path/to/GR00T-WholeBodyControl
export PROMPT="pick up the object and place it"

GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT"
```

For experimental RTC live testing, use the same client command with:

```bash
  --enable-rtc-prefetch \
  --rtc-prefetch-step 15
```

Watch both sides during live tests:

- server `requests.jsonl`: `elapsed_s`, `boundary_fsq_l2`, `rtc_active`, `rtc_exec_steps`,
  `rtc_prefix_steps`
- client logs: prefetch start step, elapsed ticks, handoff index, `ready_before_boundary`, and
  freeze ticks
