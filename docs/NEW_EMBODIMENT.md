# Add a new embodiment

The repository includes **`example_embodiment`**, using a **Franka Panda/FR3 with a parallel gripper** as the concrete example: one front RGB camera, seven arm joints and one gripper-opening value. Its standalone launcher uses the G1 optimizer settings with a 20,000-step schedule and an 8-D interface; the data config enables independent sampling for small custom datasets.

> **Example contract:** 30 Hz; 8-D state and 8-D **absolute** action; one front RGB camera. Supply synchronized LeRobot-v2 data under `data/example_embodiment/`; see [dataset layout](DATA.md#dataset-layout). Use **at least 50 frames and one nonempty instruction per episode**. The inherited sampler checks language at block anchors, so split instruction changes into separate episodes before conversion.

| Slice | State | Action | Unit |
|---|---|---|---|
| `[0:7]` | Measured arm joints `q[0:7]` | Target arm joint positions | radians |
| `[7:8]` | Measured total gripper opening | Target total gripper opening | metres |

This follows libfranka's [seven measured joint positions](https://frankarobotics.github.io/libfranka/latest/structfranka_1_1RobotState.html) and [gripper opening width](https://frankarobotics.github.io/libfranka/0.20.4/structfranka_1_1GripperState.html). The example selects these eight state values; joint velocities and end-effector poses are available on the robot but are not inputs to this recipe. The two gripper fingers are represented by one opening width.

## 1. Register the tag

These entries are already included:

| File | Entry |
|---|---|
| [embodiment_tags.py](../groot/vla/data/schema/embodiment_tags.py) | `EXAMPLE_EMBODIMENT = "example_embodiment"` |
| [transform/base.yaml](../groot/vla/configs/model/we_dream/transform/base.yaml) | `example_embodiment: 45` |
| [convert_lerobot_to_gear.py](../scripts/data/convert_lerobot_to_gear.py) | `"example_embodiment"` in `VALID_EMBODIMENT_TAGS` |

> **Choose a unique ID.** `45` is now reserved for this example. Another robot needs a new tag and an unused ID. Duplicate IDs can silently select another embodiment's earlier prompt branch. This ID routes metadata/text; it does not create a separate learned projector. Do not renumber existing tags.

## 2. Define modalities, transforms and the prompt

In [the base data config](../groot/vla/configs/data/we_dream/base_48_wan_fine_aug_relative.yaml), search for `example_embodiment`:

- `modality_config_example_embodiment`: `video.front`, `state.joint_position`, `state.gripper_width`, `action.joint_position`, `action.gripper_width`, `annotation.task`.
- `transform_example_embodiment`: G1's crop/resize/color augmentation; per-key q99 normalization; joints then gripper concatenation.
- `modality_configs`, `transforms`, `metadata_versions` and `fps`: register the new tag. Video is transformed to **320×176**.

In [we_dream_cotrain.py](../groot/vla/model/we_dream/transform/we_dream_cotrain.py), both text-handling branches include the example's prefix:

```text
A single-view video shows that a robot <task text>
```

Store plain task descriptions such as `pick up the cup`; do not add the prefix or routing markers to your dataset.

Generate GEAR metadata for the existing LeRobot data:

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/example_embodiment \
  --embodiment-tag example_embodiment \
  --state-keys '{"joint_position":[0,7],"gripper_width":[7,8]}' \
  --action-keys '{"joint_position":[0,7],"gripper_width":[7,8]}' \
  --task-key annotation.task
```

> **Conversion notes**
> - Use `observation.images.front`, measured state and commanded targets at matching timestamps. Changing `fps` alone does not resample data.
> - Conversion writes metadata; it does not repair recordings. Existing metadata is preserved unless `--force` is supplied. After changing slices, tags or data, regenerate it with `--force`. Keep the in-place form above: forcing an existing separate `--output-path` replaces that destination.
> - Statistics must come from your training data; setting a split does not recompute them. Shuffle episodes before numbering to improve shard diversity; whole-episode shards may still contain only one long recording. See [G1 conversion/merge guidance](G1_FINETUNE.md#convert-selected-training-recordings).

## 3. Configure and launch finetuning

[example_embodiment.yaml](../groot/vla/configs/data/we_dream/example_embodiment.yaml) selects this tag with weight 1, uses its own metadata, and disables relative-action conversion. [finetune_example_embodiment.sh](../scripts/train/finetune_example_embodiment.sh) is a complete standalone recipe.

| Setting | Default |
|---|---|
| Backend / allocation | ZeRO-3 / 1 node × 8 GPUs |
| State / action dimensions | `8` / `8` |
| Data root (`EXAMPLE_DATA_ROOT`) | `data/example_embodiment` |
| Output (`OUTPUT_DIR`) | `checkpoints/we-dream-example-embodiment` |
| Steps / batch per GPU | `20000` / `4` |
| LR / warmup / weight decay | `1e-5` / `0.05` / `1e-5` |
| Training sample after padding | 33 frames → 9 video latents; 96 actions; 4 states |
| Block sizes / maximum blocks | 24 actions + 1 state per block / 4 blocks |
| Shard steps / sampling rate | `10000` / `0.1`, as in G1 |
| `train_dataset.mixture_kwargs.independent_worker_sampling` | `true`: distinct, reproducible anchor streams per rank/worker |

> State/action vectors wider than their configured maxima are rejected. Smaller vectors are zero-padded and masked; verify the selected slices still include every intended channel.

Install the [training environment](ENVIRONMENT.md#h100-training), download the [base files and pretrained model](CHECKPOINTS.md), then:

```bash
python examples/validate_example_embodiment.py --root data/example_embodiment

PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-2kh \
  sbatch scripts/train/finetune_example_embodiment.sh
```

The validator scans the training split without changing data; it checks metadata, all state/action rows, instruction boundaries and timestamps. It does not establish physical camera/action synchronization or decode every video frame.

Without Slurm, replace `sbatch` with `bash`. For a short check, set `MAX_STEPS=2 SAVE_STEPS=2 PER_DEVICE_BS=1 OUTPUT_DIR=checkpoints/example-smoke`; use a fresh output directory for the full run to avoid resuming that short scheduler. Shared options are in [Pretraining](PRETRAIN.md#recipe-parameters).

> **Keep the temporal layout together.** With padding enabled, the current model expects four blocks; keep `num_frames=33`, `max_chunk_size=4`, `num_frame_per_block=2`, `num_action_per_block=24` and `frame_seqlen=220`. Shorter valid samples are padded and excluded from the loss using `num_valid_chunks`. Adding cameras also requires an explicit view layout, prompt and token-count update; `num_views` alone is insufficient.

> **Weight loading:** the loader skips **individual shape-mismatched tensors**, not whole modules. From the released 1-D-state / 32-D-latent model to this 8-D example, four tensors keep their initialization: `state_encoder.layer1.W`, `action_encoder.W1.W`, and `action_decoder.layer2.W` / `.b`. Matching hidden layers and input biases load. Check `experiment_cfg/skipped_mismatched_keys.json`. Same-sized tensors also load when their meanings differ; another robot's 8-D head is not automatically reset.

The CPU integration check exercises registration, metadata conversion, the actual sharded reader/transforms, prompt collation and the 8-D model interface:

```bash
python -m unittest discover -s tests -p '*embodiment*.py' -v
```

## 4. If some channels should be relative

The released G1 recipe and this example use absolute targets. The reader also supports relative actions. To make only the arm joints relative:

```bash
# Keep raw parquet actions absolute; compute the matching relative statistics.
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/example_embodiment \
  --embodiment-tag example_embodiment \
  --state-keys '{"joint_position":[0,7],"gripper_width":[7,8]}' \
  --action-keys '{"joint_position":[0,7],"gripper_width":[7,8]}' \
  --task-key annotation.task \
  --relative-action-keys joint_position --action-horizon 24 --force

python examples/validate_example_embodiment.py \
  --root data/example_embodiment --relative-joints

PRETRAINED_MODEL_PATH=checkpoints/we-dream-latent-2kh \
  sbatch scripts/train/finetune_example_embodiment.sh \
    relative_action=true 'relative_action_keys=[joint_position]'
```

> **Relative-action checks**
> - `--non-absolute-feature-keys` controls metadata/padding semantics; it does **not** perform delta conversion. Leave it unset here: stored parquet values remain absolute.
> - Selection is by **logical key**, not individual array index. For a subset of joints, create matching state/action keys for that slice. Their dimensions, units and reference frame must agree.
> - The sharded reader subtracts the state at the **start of each 24-action block**, not the preceding action. The gripper stays absolute. Keep `relative_action_per_horizon=false` for this example.
> - The current reader fixes this block length at **24**. Changing it requires updating the reader, sampling configuration and relative-statistics horizon together. Regenerate statistics after changing the data or convention; do not subtract twice or reuse absolute-action statistics.
> - Deployment must inverse-normalize, then add the matching reference state. Supply the exact `state.<key>`; missing state can silently skip restoration. General rotation representations need an appropriate rotation transform rather than component-wise subtraction.

## 5. Connect your robot

Implement an arm-specific client/server adapter; the supplied G1 interfaces and SONIC token postprocessing are not arm adapters. Use the same key order, units, measured-state timing and image geometry. Reuse saved normalization metadata and evaluation transforms (centre crop, no training color jitter). Check normalization/inverse normalization on recorded observations before connecting the controller.
