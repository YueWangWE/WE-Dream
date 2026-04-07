# python scripts/data/convert_lerobot_to_gear.py \
#     --dataset-path /path/to/your_dataset \
#     --embodiment-tag <EMBODIMENT> \
#     --state-keys '{"joint_pos": [0, 6], "gripper_pos": [6, 7]}' \
#     --action-keys '{"joint_pos": [0, 6], "gripper_pos": [6, 7]}' \
#     --relative-action-keys joint_pos gripper_pos \
#     --task-key annotation.task


python scripts/data/convert_lerobot_to_gear.py \
    --dataset-path /hfm/boqian/liboqian_data/data/real_data/lerobot/g1/Pick_bottle_and_turn_and_pour_into_cup \
    --output-path /hfm/boqian/liboqian_data/data/real_data/gear/g1/Pick_bottle_and_turn_and_pour_into_cup_absolute \
    --embodiment-tag real_teleop_g1 \
    --state-keys '{"left_hand": [0, 7], "right_hand": [7, 14], "left_arm": [14, 21], "right_arm": [21, 28], "rpy": [28, 31], "height": [31, 32]}' \
    --action-keys '{"left_hand": [0, 7], "right_hand": [7, 14], "left_arm": [14, 21], "right_arm": [21, 28], "rpy": [28, 31], "height": [31, 32], "torso_vx": [32, 33], "torso_vy": [33, 34], "torso_vyaw": [34, 35], "torso_dyaw": [35, 36]}' \
    --non-absolute-feature-keys torso_vx torso_vy torso_vyaw torso_dyaw

    # --relative-action-keys left_hand right_hand left_arm right_arm rpy height \

# '{"left_hand": [0, 7], "right_hand": [7, 14], "left_arm": [14, 21], "right_arm": [21, 28], "rpy": [28, 31], "height": [31, 32], "torso_vx": [32, 33], "torso_vy": [33, 34], "torso_vyaw": [34, 35], "target_yaw/torso_dyaw": [35, 36]}'