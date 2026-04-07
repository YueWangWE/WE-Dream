python scripts/data/convert_raw_to_lerobot.py \
    --data-root /hfm/boqian/liboqian_data/data/real_data/raw/ \
    --work-dir /hfm/boqian/liboqian_data/data/real_data/lerobot/ \
    --task Pick_bottle_and_turn_and_pour_into_cup \
    --category g1 \


# dir structure:
# real_data/
# ├── gear
# │   └── g1
# ├── lerobot
# │   └── g1
# │       └── Pick_bottle_and_turn_and_pour_into_cup
# │           ├── data
# │           ├── meta
# │           └── videos
# └── raw
#     └── g1
#         └── Pick_bottle_and_turn_and_pour_into_cup
#             ├── episode_0
#             ├── episode_1
