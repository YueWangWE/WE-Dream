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
- `--warmup-prompt` runs one zero-observation inference before accepting websocket clients, so the
  first robot request does not pay prompt-encoding and first-CUDA-path latency.
- The original GR00T `g1_sonic_client.py` is left unchanged.
- FastWAM uses a separate `g1_sonic_fastwam_client.py` copy in the GR00T repo. That copy supports
  `GR00T_ROOT`, `--dry-run`, and `--max-chunks`.
- `--dry-run --max-chunks N` queries camera/state/server without sending WBC start/stop/token
  messages.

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

## 3. Start The Local FastWAM Server

```bash
export DREAMZERO_ROOT=/path/to/DreamZero-private
cd "$DREAMZERO_ROOT/baselines/FastWAM"
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
export CKPT=/path/to/google_drive_bundle/step_005300.pt
export STATS=/path/to/google_drive_bundle/dataset_stats.json
export PROMPT="pick up the object and place it"

PYTHONPATH="$DREAMZERO_ROOT:$PWD/src:${PYTHONPATH:-}" \
python scripts/serve_g1_sonic_server.py \
  --checkpoint "$CKPT" \
  --dataset-stats "$STATS" \
  --port 5000 \
  --device cuda:0 \
  --num-inference-steps 5 \
  --warmup-prompt "$PROMPT"
```

Keep this terminal running. A healthy startup ends with logs like:

```text
Ready: image=320x192 action_horizon=24 action_dim=78 device=cuda:0
Running warmup inference for prompt: ...
Warmup finished in ...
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

Use `<server-host>` as the GPU server IP if the server is on a different machine. If server and
client are on the same machine, use `localhost`.

Expected dry-run output should show chunk shapes and action ranges, then exit after `--max-chunks`:

```text
[DryRun] Chunk 1: shape=(24, 78), range=[...]
[DryRun] Chunk 2: shape=(24, 78), range=[...]
[DryRun] Reached max_chunks=2; stopping.
```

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
