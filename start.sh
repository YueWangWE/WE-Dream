# Historical resource-allocation detail omitted.
    scripts/serve/g1_sonic_server.py \
    --port 5000 \
    --enable-dit-cache \
    --include-neck \
    --model-path ./checkpoints/dz_g1neck_pnp_pourwater_wanbase/checkpoint-12000 \
    --warmup-mode action_only \
    --fp8 \
    --fp8-mode dynamic \
    --fp8-text-encoder \
    --fp8-token-embedding \
    --fp8-kv-cache