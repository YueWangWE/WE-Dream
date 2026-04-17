# Historical resource-allocation detail omitted.

PYTHONPATH=. python -m torch.distributed.run \
    --standalone \
# Historical resource-allocation detail omitted.
    scripts/serve/g1_sonic_server.py \
    --port 5000 \
    --enable-dit-cache \
    --model-path ... \
    --warmup-mode both
