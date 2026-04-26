#!/bin/bash
# Historical resource-allocation detail omitted.
#
# Usage:
#   # Auto-detect remaining shards (where shard_<id>.parquet does not exist yet):
#   bash scripts/data/submit_lam_extraction_30hz_egoverse_finish.sh
#
#   # Or pass a space-separated list of shard IDs explicitly:
#   SHARD_IDS="0 5 17 42 ..." bash scripts/data/submit_lam_extraction_30hz_egoverse_finish.sh
#
# IMPORTANT: num_shards stays at 128 so the episode assignment per shard_idx is
# Historical resource-allocation detail omitted.

set -euo pipefail

# Historical resource-allocation detail omitted.
TOTAL_SHARDS=128
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
ACCOUNT="nvr_av_foundations"
JOB_NAME="lam_extract_egoverse_30hz_finish"

PROJECT_DIR="/lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/users/yuewang/workspace/project7"
CONDA_ENV="/lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/users/yuewang/workspace/envs/dreamzero"
IMAGE="${CONTAINER_IMAGE:?Set CONTAINER_IMAGE}"

INDEX_JSONL="data/egoverse/index/egoverse_index.jsonl"
FRAME_SOURCE="egoverse_zarr"
LAM_ROOT="./external/lam_project"
LAM_CKPT="../DreamDojo/checkpoints/LAM_400k.ckpt"
BATCH_SIZE=256
OUTPUT_DIR="data/egoverse/manifests"
SHARD_DIR="${OUTPUT_DIR}/lam_shards_30hz_16"

# ============ Determine which shards still need running ============
if [ -z "${SHARD_IDS:-}" ]; then
    # Auto-detect: a shard is considered "done" only if shard_<id>.parquet exists.
    # Partial progress lives in shard_<id>_parts/ and will be picked up by --resume.
    REMAINING=()
    for i in $(seq 0 $((TOTAL_SHARDS - 1))); do
        if [ ! -f "${PROJECT_DIR}/${SHARD_DIR}/shard_${i}.parquet" ]; then
            REMAINING+=("$i")
        fi
    done
    SHARD_IDS="${REMAINING[@]}"
fi

# Convert to array and validate count
read -r -a SHARD_ARR <<< "${SHARD_IDS}"
NUM_REMAINING=${#SHARD_ARR[@]}
MAX_PER_JOB=$((NUM_NODES * NUM_GPUS))

echo "Remaining shards (${NUM_REMAINING}): ${SHARD_ARR[*]}"
if [ "${NUM_REMAINING}" -eq 0 ]; then
    echo "Nothing to do. All ${TOTAL_SHARDS} shard parquets already exist."
    exit 0
fi
if [ "${NUM_REMAINING}" -gt "${MAX_PER_JOB}" ]; then
# Historical resource-allocation detail omitted.
    echo "Increase NUM_NODES or submit in multiple batches via SHARD_IDS."
    exit 1
fi

# Pack into a space-separated string; node N handles indices [N*8, N*8+7] in SHARD_ARR.
SHARD_LIST_STR="${SHARD_ARR[*]}"

# ============ Build command ============
PYTHON="${CONDA_ENV}/bin/python"

setup="export PATH=${CONDA_ENV}/bin:\$PATH; \
export PYTHONNOUSERSITE=1; \
cd ${PROJECT_DIR}; \
mkdir -p ${SHARD_DIR}; \
echo DEBUG: which python=\$(which python); \
python -c 'import tqdm; print(\"tqdm OK:\", tqdm.__file__)' || echo 'tqdm MISSING';"

extract_cmd="
SHARD_LIST=(${SHARD_LIST_STR})
TOTAL_REMAINING=\${#SHARD_LIST[@]}
NODE_ID=\${SLURM_NODEID:-\${SLURM_LOCALID:-\${PMIX_RANK:-0}}}
BASE_IDX=\$((NODE_ID * ${NUM_GPUS}))
# Historical resource-allocation detail omitted.

PIDS=()
# Historical resource-allocation detail omitted.
    SLOT=\$((BASE_IDX + GPU_ID))
    if [ \${SLOT} -ge \${TOTAL_REMAINING} ]; then
        echo \"  [node \${NODE_ID} gpu \${GPU_ID}] no shard assigned (slot \${SLOT} >= \${TOTAL_REMAINING})\"
        continue
    fi
    SHARD_ID=\${SHARD_LIST[\${SLOT}]}
    { echo \"[node \${NODE_ID} gpu \${GPU_ID}] shard=\${SHARD_ID} hostname=\$(hostname)\"; \
    CUDA_VISIBLE_DEVICES=\${GPU_ID} PYTHONPATH=${PROJECT_DIR} PYTHONUNBUFFERED=1 ${PYTHON} scripts/data/extract_dreamdojo_latent_actions.py \
        --index_jsonl ${INDEX_JSONL} \
        --frame_source ${FRAME_SOURCE} \
        --lam_root ${LAM_ROOT} \
        --lam_ckpt ${LAM_CKPT} \
        --device cuda:0 \
        --batch_size ${BATCH_SIZE} \
        --shard_idx \${SHARD_ID} --num_shards ${TOTAL_SHARDS} \
        --resume \
        --output_parquet ${SHARD_DIR}/shard_\${SHARD_ID}.parquet; \
    } 2>&1 | stdbuf -oL tr -d '\\000' > ${SHARD_DIR}/shard_\${SHARD_ID}.log &
    PIDS+=(\$!)
    echo \"  shard \${SHARD_ID} -> cuda:\${GPU_ID} (pid \$!)\"
done

echo \"[node \${NODE_ID}] Waiting for launched shards...\"
wait
echo \"[node \${NODE_ID}] All shards done.\"
"

cmd="${setup} ${extract_cmd}"

# ============ Submit ============
submit_job \
# Historical resource-allocation detail omitted.
    --gpu ${NUM_GPUS} \
    --cpu 80 \
    --mem 0 \
    --account ${ACCOUNT} \
    --partition polar,polar3,polar4,grizzly \
    --tasks_per_node=1 \
    -n ${JOB_NAME} \
    --duration 4 \
    --autoresume_uninstrumented \
    --exclusive \
    --mounts='/lustre/:/lustre/' \
    --image="${IMAGE}" \
    --command "${cmd}"

echo "Job submitted: ${JOB_NAME}"
echo "  nodes: ${NUM_NODES}, gpus/node: ${NUM_GPUS}, remaining shards: ${NUM_REMAINING}"
echo "  num_shards (partition key): ${TOTAL_SHARDS}  <- unchanged, so episode assignment matches original"
echo "  shards dir: ${PROJECT_DIR}/${SHARD_DIR}"
echo "  resume: enabled (reuses shard_<id>_parts/ from previous runs)"
