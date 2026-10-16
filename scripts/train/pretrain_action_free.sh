#!/usr/bin/env bash
#SBATCH --job-name=we-dream-actionfree
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --output=slurm-%j.out
# Activate we-dream-train and submit from the repository root.
# This file contains the complete recipe and launches itself once per Slurm node.
set -euo pipefail

backend="${BACKEND:-fsdp2}"
worker=0
hydra_args=()
while (($#)); do
  case "$1" in
    --backend)
      if (($# < 2)); then echo '--backend requires fsdp2 or zero3' >&2; exit 2; fi
      backend="$2"; shift 2 ;;
    --backend=*) backend="${1#*=}"; shift ;;
    --worker) worker=1; shift ;;
    -h|--help)
      cat <<'USAGE'
Usage: bash scripts/train/pretrain_action_free.sh [--backend fsdp2|zero3] [Hydra overrides...]
       sbatch scripts/train/pretrain_action_free.sh [--backend fsdp2|zero3] [Hydra overrides...]
Default: fsdp2, 4 node(s) x 8 GPUs. Use DRY_RUN=1 to print the command.
Match NNODES and GPUS_PER_NODE to the resources requested with sbatch.
Manual launch: NNODES, GPUS_PER_NODE, NODE_RANK, MASTER_ADDR, MASTER_PORT.
Paths: WAN_CKPT_DIR, TOKENIZER_DIR, PRETRAINED_MODEL_PATH, OUTPUT_DIR.
Training overrides: LEARNING_RATE, WARMUP_RATIO, WEIGHT_DECAY, MAX_STEPS,
SAVE_STEPS, SAVE_TOTAL_LIMIT, PER_DEVICE_BS, GRADIENT_ACCUMULATION_STEPS.
BACKEND is also accepted as an environment variable; --backend takes precedence.
USAGE
      exit 0 ;;
    --) shift; hydra_args+=("$@"); break ;;
    *) hydra_args+=("$1"); shift ;;
  esac
done
[[ "$backend" != zero3 ]] || backend=deepspeed
case "$backend" in fsdp2|deepspeed) ;; *) echo '--backend must be fsdp2 or zero3' >&2; exit 2;; esac

# Slurm runs a spooled copy of this script, so resolve the checkout from the
# submission directory. REPO_ROOT can override it; direct bash uses this file.
repo_root="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "$repo_root"
if [[ ! -f groot/vla/configs/conf.yaml ]]; then
  echo 'Run sbatch from the repository root, or set REPO_ROOT to the checkout.' >&2
  exit 2
fi

# Distributed execution and runtime environment.
export NNODES="${NNODES:-${SLURM_NNODES:-4}}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export MASTER_ADDR="${MASTER_ADDR:-}"
export PYTHONPATH=".:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export DECORD_EOF_RETRY_MAX="${DECORD_EOF_RETRY_MAX:-100000}"
# Node-local storage avoids concurrent compiler writes on a shared filesystem.
export WE_DREAM_CACHE_DIR="${WE_DREAM_CACHE_DIR:-/tmp/we-dream-${USER:-user}-${SLURM_JOB_ID:-local}}"
export TRITON_CACHE_DIR="$WE_DREAM_CACHE_DIR/triton"
export TORCHINDUCTOR_CACHE_DIR="$WE_DREAM_CACHE_DIR/inductor"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-garbage_collection_threshold:0.8}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

if [[ -z "$MASTER_ADDR" ]]; then
  if [[ -n "${SLURM_JOB_NODELIST:-}" ]]; then
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
  elif [[ "$NNODES" == 1 || "${DRY_RUN:-0}" == 1 ]]; then MASTER_ADDR=127.0.0.1
  else echo 'For manual multi-node launch, set MASTER_ADDR and NODE_RANK on each node.' >&2; exit 2; fi
fi
if [[ -n "${SLURM_JOB_ID:-}" && "$worker" == 0 && "${DRY_RUN:-0}" != 1 ]]; then
  exec srun --ntasks="$NNODES" --ntasks-per-node=1 bash scripts/train/pretrain_action_free.sh --worker --backend "$backend" "${hydra_args[@]}"
fi

# Model, optimization, and video/action sampling.
node_rank="${NODE_RANK:-${SLURM_NODEID:-0}}"
wan="${WAN_CKPT_DIR:-checkpoints/Wan2.1-I2V-14B-480P}"
tokenizer="${TOKENIZER_DIR:-checkpoints/umt5-xxl}"
output="${OUTPUT_DIR:-checkpoints/we-dream-actionfree}"
cmd=(
  "${PYTHON:-python}"
  -m torch.distributed.run
  --nnodes="$NNODES"
  --nproc_per_node="$GPUS_PER_NODE"
  --node_rank="$node_rank"
  --master_addr="$MASTER_ADDR"
  --master_port="$MASTER_PORT"
  --module groot.vla.experiment.experiment
  "data=we_dream/latent_pretrain_relative_multi"
  model=we_dream/vla
  "training_backend=$backend"
  train_architecture=full
  "report_to=${REPORT_TO:-none}"
  wandb_project=we-dream
  num_frames=33
  action_horizon=24
  num_views=1
  num_frame_per_block=2
  num_action_per_block=24
  num_state_per_block=1
  "max_state_dim=${MAX_STATE_DIM:-1}"
  "max_action_dim=${MAX_ACTION_DIM:-32}"
  seed=42
  "learning_rate=${LEARNING_RATE:-3e-5}"
  "warmup_ratio=${WARMUP_RATIO:-0.03}"
  "weight_decay=${WEIGHT_DECAY:-0.01}"
  "max_steps=${MAX_STEPS:-50000}"
  "save_steps=${SAVE_STEPS:-2000}"
  "save_total_limit=${SAVE_TOTAL_LIMIT:-10}"
  "per_device_train_batch_size=${PER_DEVICE_BS:-4}"
  "gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS:-1}"
  "output_dir=$output"
  +training_args.ddp_timeout=7200
  +training_args.save_only_model=false
  pad_to_max_frames_zero3=true
  save_strategy=steps
  upload_checkpoints=false
  bf16=true
  tf32=true
  eval_bf16=true
  dataloader_pin_memory=false
  dataloader_num_workers=1
  image_resolution_width=320
  image_resolution_height=176
  max_chunk_size=4
  frame_seqlen=220
  dataset_shard_sampling_rate=0.1
  save_lora_only=false
  "dit_version=$wan"
  "text_encoder_pretrained_path=$wan/models_t5_umt5-xxl-enc-bf16.pth"
  "image_encoder_pretrained_path=$wan/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
  "vae_pretrained_path=$wan/Wan2.1_VAE.pth"
  "tokenizer_path=$tokenizer"
  ++action_head_cfg.config.defer_lora_injection=false
  "++action_head_cfg.config.action_attend_video_ratio=${ACTION_ATTEND_VIDEO_RATIO:-0.5}"
)
if [[ "$backend" == fsdp2 ]]; then
  cmd+=(
    training_args.deepspeed=
    training_patches.compile_attention=true
    training_patches.compile_mode=reduce-overhead
  )
else
  cmd+=(
    training_args.deepspeed=groot/vla/configs/deepspeed/zero3.json
    training_patches.compile_attention=false
    training_patches.compile_mode=default
  )
fi

# Processed dataset locations.
data_root="${DATA_ROOT:-data/pretrain}"
cmd+=(
  "pretrain_data_root_egodex=${LATENT_DATA_EGODEX:-$data_root/egodex_latentaction}"
  "pretrain_data_root_egoverse_360=${LATENT_DATA_EGOVERSE_360:-$data_root/egoverse_360_latentaction}"
  "pretrain_data_root_egoverse_480=${LATENT_DATA_EGOVERSE_480:-$data_root/egoverse_480_latentaction}"
)
cmd+=(
  action_free=true
)

if [[ -n "${PRETRAINED_MODEL_PATH:-}" && "$PRETRAINED_MODEL_PATH" != none ]]; then
  cmd+=(
    "pretrained_model_path=$PRETRAINED_MODEL_PATH"
    ++action_head_cfg.config.skip_component_loading=true
  )
fi
# Extra Hydra arguments are appended verbatim and can override defaults.
cmd+=(
  "${hydra_args[@]}"
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; exit 0; fi
mkdir -p "$output" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
exec "${cmd[@]}"
