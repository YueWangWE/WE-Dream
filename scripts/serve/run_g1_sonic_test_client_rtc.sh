#!/usr/bin/env bash
# G1 Sonic open-loop RTC test client. Talks to the RTC server
# (run_g1_sonic_server_rtc_fp8.sh) and reports action L1 vs GT.
# Run from the repo root (DreamZero-private).
set -euo pipefail

# NOTE: do NOT use $HOST here -- conda activation exports HOST=x86_64-conda-linux-gnu
# (the autoconf build triplet), which would clobber the default and break DNS.
SERVER_HOST=${SERVER_HOST:-localhost}
PORT=${PORT:-5000}
NUM_CHUNKS=${NUM_CHUNKS:-200}          # number of RTC steps (each advances s=12 actions)
EXECUTION_HORIZON=${EXECUTION_HORIZON:-12}   # s / smin
INFERENCE_DELAY=${INFERENCE_DELAY:-10}       # d / dinit (open-loop: only affects the mask)
GUIDANCE_WEIGHT=${GUIDANCE_WEIGHT:-5.0}
MASK_SCHEDULE=${MASK_SCHEDULE:-exponential}
VIDEO_DIR=${VIDEO_DIR:-./data/g1_sonic_lerobot_throw_trash/videos/chunk-000/observation.images.head}
VIDEO_NAME=${VIDEO_NAME:-episode_000000.mp4}
PROMPT=${PROMPT:-"pick the white toy and turn left and walk and throw it into the trash can"}

CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/serve/g1_sonic_test_client_rtc.py \
    --host "${SERVER_HOST}" --port "${PORT}" \
    --video-dir "${VIDEO_DIR}" \
    --video-name "${VIDEO_NAME}" \
    --num-chunks "${NUM_CHUNKS}" \
    --prompt "${PROMPT}" \
    --include-neck --action-only \
    --execution-horizon "${EXECUTION_HORIZON}" \
    --inference-delay "${INFERENCE_DELAY}" \
    --guidance-weight "${GUIDANCE_WEIGHT}" \
    --mask-schedule "${MASK_SCHEDULE}"
