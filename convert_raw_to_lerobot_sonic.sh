python scripts/data/convert_g1_sonic_to_lerobot.py \
  --input-dir /hfm/boqian/liboqian_data/data/real_data/raw/g1/Pick_bottle_and_turn_and_pour_into_cup_sonic \
  --output-root /hfm/boqian/liboqian_data/data/real_data/lerobot/g1/Pick_bottle_and_turn_and_pour_into_cup_sonic \
  --task-text "pick the bottle and turn and pour into cup" \
  --fps 30 \
  --train-ratio 1.0 \
  --val-ratio 0.0 \
  --test-ratio 0.0 \
  --overwrite