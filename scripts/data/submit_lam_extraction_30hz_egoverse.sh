#!/bin/bash
# Historical resource-allocation detail omitted.
# Usage: bash scripts/data/submit_lam_extraction.sh

set -euo pipefail

# ============ Config ============
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
ACCOUNT="nvr_av_foundations"
JOB_NAME="lam_extract_egoverse_30hz"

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
MERGED="${OUTPUT_DIR}/dreamdojo_latent_actions.parquet"

# ============ Build command ============
# Historical resource-allocation detail omitted.
# All nodes write to the same shared Lustre directory.

PYTHON="${CONDA_ENV}/bin/python"

setup="export PATH=${CONDA_ENV}/bin:\$PATH; \
export PYTHONNOUSERSITE=1; \
cd ${PROJECT_DIR}; \
mkdir -p ${SHARD_DIR}; \
echo DEBUG: which python=\$(which python); \
python -c 'import tqdm; print(\"tqdm OK:\", tqdm.__file__)' || echo 'tqdm MISSING';"

# Per-node: launch 8 extract processes (one per GPU), then wait.
# SLURM_NODEID gives 0-15, shard range = [NODEID*8, NODEID*8+7]
extract_cmd="
NODE_ID=\${SLURM_NODEID:-\${SLURM_LOCALID:-\${PMIX_RANK:-0}}}
BASE_SHARD=\$((NODE_ID * ${NUM_GPUS}))
echo \"[node \${NODE_ID}] hostname=\$(hostname) SLURM_NODEID=\${SLURM_NODEID:-unset} SLURM_LOCALID=\${SLURM_LOCALID:-unset} PMIX_RANK=\${PMIX_RANK:-unset}\"
# Historical resource-allocation detail omitted.

PIDS=()
# Historical resource-allocation detail omitted.
    SHARD_ID=\$((BASE_SHARD + GPU_ID))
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

echo \"[node \${NODE_ID}] Waiting for ${NUM_GPUS} shards...\"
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
echo "  nodes: ${NUM_NODES}, gpus/node: ${NUM_GPUS}, total shards: ${TOTAL_SHARDS}"
echo "  shards: ${PROJECT_DIR}/${SHARD_DIR}"
echo "  merged: ${PROJECT_DIR}/${MERGED}"
echo "  resume: enabled (autoresume every 4h)"
