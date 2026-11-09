#!/usr/bin/env bash
# Server-only launcher; camera/control services and clients start separately.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mode="${1:-rtc-fp8}"; if [[ $# -gt 0 ]]; then shift; fi
quant=(--fp8 --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding --fp8-kv-cache)
case "$mode" in
  rtc-fp8) server=g1_sonic_server_rtc.py; default_steps=4; warmup=action_only; export RTC_STRIDE1=1 ;;
  fp8) server=g1_sonic_server.py; default_steps=8; warmup=action_only; export RTC_STRIDE1=0 ;;
  bf16) server=g1_sonic_server.py; default_steps=8; warmup=both; quant=(); export RTC_STRIDE1=0 ;;
  *) echo 'Usage: serve.sh [rtc-fp8|fp8|bf16] [server arguments]' >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NUM_DIT_STEPS="${NUM_DIT_STEPS:-$default_steps}"
export PYTHONPATH=".:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-cache/inductor/$mode-step$NUM_DIT_STEPS}"
cmd=("${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node=1 --local-addr 127.0.0.1
     "scripts/serve/$server" --host "${POLICY_HOST:-127.0.0.1}" --port "${POLICY_PORT:-5000}"
     --model-path "${MODEL_PATH:-checkpoints/we-dream-g1/checkpoint-20000}"
     --include-neck --warmup-mode "${WARMUP_MODE:-$warmup}" "${quant[@]}" "$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'NUM_DIT_STEPS=%q RTC_STRIDE1=%q ' "$NUM_DIT_STEPS" "$RTC_STRIDE1"
  printf '%q ' "${cmd[@]}"; printf '\n'; exit 0
fi
# Required by the recorded Blackwell environment's cold compilation path.
ulimit -s 1048576
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
exec "${cmd[@]}"
