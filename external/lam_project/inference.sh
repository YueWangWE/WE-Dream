# 完整参数
python inference.py \
    --ckpt /hfm/boqian/liboqian_data/checkpoints/DreamDojo-LAM/LAM_400k.ckpt \
    --video /hfm/data/real_teleop_g1/lerobot/Spray_the_bowl_and_wipe_it_and_stack_it_up/videos/chunk-000/egocentric/episode_000002.mp4 \
    --output outputs/result.mp4 \
    --fps 15 \
    --downsample 5 \
    --batch_size 16 \
    --device cuda:2 \
    # --save_frames \
    # --frames_dir ./frames