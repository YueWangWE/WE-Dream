export CUDA_VISIBLE_DEVICES=0
PYTHONPATH=. python scripts/serve/g1_sonic_test_client.py \
    --host localhost \
    --port 5000 \
    --video-dir ./data/g1_sonic_lerobot_pickbottle/videos/chunk-000/observation.images.head \
    --video-name episode_000000.mp4 \
    --num-chunks 20 \
    --prompt "pick the bottle and turn and pour into cup" \
    --action-only