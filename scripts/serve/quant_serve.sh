#!/usr/bin/env bash
# RTC fp8 server from a prequantized snapshot, with regional compile and RTC-only warmup.
# Export the snapshot once with scripts/tools/export_prequant.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
model_path="${MODEL_PATH:-checkpoints/we-dream-g1/checkpoint-20000}"
export MODEL_PATH="$model_path"
export REGIONAL_COMPILE="${REGIONAL_COMPILE:-true}"
exec bash scripts/serve/serve.sh rtc-fp8 \
  --prequant "${PREQUANT:-$model_path/prequant/prequant_dynamic.pt}" \
  --warmup-rtc-only "$@"
