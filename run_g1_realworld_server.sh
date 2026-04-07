SCRIPT_DIR=$(dirname $(realpath $0))
cd "${SCRIPT_DIR}"

# model_path="./checkpoints/dreamzero_g1_head_single_full_scancode/checkpoint-10000"
model_path="./checkpoints/dreamzero_g1_head_single_full_pickbread/checkpoint-10000"
host="0.0.0.0"
port=8000
device="cuda:0"
video_fps=30
output_root="./results_g1_real_world"
cuda_visible_devices=1

CUDA_VISIBLE_DEVICES=${cuda_visible_devices} \
python scripts/online/g1_ws_server.py \
  --model_path "${model_path}" \
  --host "${host}" \
  --port "${port}" \
  --device "${device}" \
  --video_fps "${video_fps}" \
  --output_root "${output_root}"

