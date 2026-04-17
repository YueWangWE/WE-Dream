export CUDA_VISIBLE_DEVICES=4
python test_client_AR.py \
    --port 5000 \
    --video-dir /hfm/boqian/liboqian_data/data/real_data/gear/g1/Pick_bottle_and_turn_and_pour_into_cup_absolute/videos/chunk-000/egocentric \
    --video-name episode_000014.mp4 \
    --num-chunks 35 \
    --prompt "Pick the bottle and turn right and pour into cup." \
    --action-only