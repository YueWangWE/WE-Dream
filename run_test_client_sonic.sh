export CUDA_VISIBLE_DEVICES=0
PYTHONPATH=. python scripts/serve/g1_sonic_test_client.py \
    --host localhost \
    --port 5000 \
    --video-dir /hfm/boqian/liboqian_data/data/real_data/gear/g1/Pick_bottle_and_turn_and_pour_into_cup_sonic/videos/chunk-000/observation.images.head \
    --video-name episode_000001.mp4 \
    --num-chunks 30 \
    --prompt "pick the bottle and turn and pour into cup" \
    # --action-only