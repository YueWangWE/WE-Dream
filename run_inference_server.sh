export CUDA_VISIBLE_DEVICES=2

python -m torch.distributed.run \
    --standalone \
# Historical resource-allocation detail omitted.
    socket_test_optimized_AR.py \
    --port 5000 \
    --enable-dit-cache \
    --model-path /hfm/boqian/liboqian_code/DreamZero-private/checkpoints/dreamzero_real_teleop_g1_full_finetune_absolute/checkpoint-20000/ \
    --warmup-mode both