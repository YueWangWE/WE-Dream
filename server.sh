export CUDA_VISIBLE_DEVICES=5
# Historical resource-allocation detail omitted.
    scripts/serve/g1_sonic_server.py \
    --port 5001 \
    --enable-dit-cache \
    --include-neck \
    --model-path ./checkpoints/dz_g1neck_pnp_pourwater_latentpretrain/checkpoint-12000 \
    --warmup-mode action_only