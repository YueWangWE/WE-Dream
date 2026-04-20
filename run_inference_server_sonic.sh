# Historical resource-allocation detail omitted.

PYTHONPATH=. python -m torch.distributed.run \
    --standalone \
# Historical resource-allocation detail omitted.
    scripts/serve/g1_sonic_server.py \
    --port 5000 \
    --enable-dit-cache \
    --model-path /hfm/boqian/liboqian_code/DreamZero-private/checkpoints/dreamzero_g1_sonic_pickbottle_0.5attend_video/checkpoint-12000 \
    --warmup-mode both
