# Pretraining

By default, pretraining initializes from the Wan2.1 checkpoint.

Use the [training environment](ENVIRONMENT.md) and [processed EgoDex/EgoVerse datasets](DATA.md#pretraining-data). These three recipes cover the `2kh` public-data setup (approximately 2,000 hours). The released 5k and 10k latent-action models also use EgoWE, which is not included in the public datasets.

See [routed attention](MODEL.md#routed-attention) for the training attention routes and their relation to action-only inference.

## Launch

The scripts default to **4 nodes × 8 GPUs with FSDP2**. The parameters below correspond to this allocation.

| Script | Target |
|---|---|
| `scripts/train/pretrain_latent.sh` | 32-D latent actions |
| `scripts/train/pretrain_hand.sh` | 48-D hand actions |
| `scripts/train/pretrain_action_free.sh` | Video prediction without action supervision |

Default launch (replace the script with the desired recipe):

```bash
sbatch scripts/train/pretrain_latent.sh
```

To override settings:

```bash
LEARNING_RATE=3e-5 \
OUTPUT_DIR=checkpoints/we-dream-latent \
  sbatch \
    --nodes=4 \
    --gpus-per-node=8 \
    --cpus-per-task=128 \
    scripts/train/pretrain_latent.sh \
    --backend fsdp2 \
    dataset_shard_sampling_rate=0.1
```

- `NAME=value` before `sbatch`: environment variables, such as `LEARNING_RATE` and `DATA_ROOT`.
- `sbatch --...` before the script: scheduler resources. Use `--nodes=2` to request two nodes; the script reads this allocation automatically.
- `--backend fsdp2|zero3` after the script: training backend; default `fsdp2`.
- `key=value` after the script: Hydra configuration overrides, using the keys in the tables below.

<a id="allocation-and-environment"></a>

<details>
<summary>Allocation and environment</summary>

| Option | Default | Meaning |
|---|---|---|
| `sbatch --nodes` | `4` | Number of nodes |
| `sbatch --gpus-per-node` | `8` | GPUs per node; also set `GPUS_PER_NODE` when changing this |
| `sbatch --cpus-per-task` | `128` | CPUs for the worker group on each node |
| `sbatch --mem` | `0` | All node memory, including CPU memory used during model initialization |
| `NNODES` | Slurm allocation; otherwise `4` | Node count for manual launch; with Slurm, use `sbatch --nodes` |
| `GPUS_PER_NODE` | `8` | Training processes per node |
| `NODE_RANK` | Slurm node rank; otherwise `0` | Node index, from `0` to `NNODES-1` |
| `MASTER_ADDR` | First Slurm host; localhost for one node | Address of node 0 |
| `MASTER_PORT` | `29500` | Distributed rendezvous port |
| `REPO_ROOT` | Submission directory; script location with direct bash | Repository checkout |
| `PYTHON` | `python` | Interpreter from the active training environment |
| `BACKEND` | `fsdp2` | Environment alternative to `--backend`; the CLI option takes precedence |
| `DRY_RUN` | `0` | Set `1` to print the command without training |
| `OMP_NUM_THREADS` | `8` | CPU threads per training process |
| `DECORD_EOF_RETRY_MAX` | `100000` | Video-reader EOF retry limit |
| `WE_DREAM_CACHE_DIR` | Job-specific directory under `/tmp` | Node-local Triton and TorchInductor caches |
| `PYTORCH_CUDA_ALLOC_CONF` | `garbage_collection_threshold:0.8` | CUDA allocator options; avoid `expandable_segments` with compiled FSDP2 attention |
| `REPORT_TO` / `WANDB_MODE` | `none` / `disabled` | Logging; use `wandb` with `online` or `offline` to enable W&B |

> **Without Slurm:** run the script with `bash` on each node. Share `NNODES`, `GPUS_PER_NODE`, `MASTER_ADDR` and `MASTER_PORT`; assign each node a distinct `NODE_RANK`.

> For single-node training, select `--backend zero3`; compiled FSDP2 may run out of GPU memory. Changing the node count does not automatically switch the backend. G1 finetuning defaults to single-node ZeRO-3.

</details>

<a id="data-and-model-paths"></a>

<details>
<summary>Data and model paths</summary>

| Environment variable | Default | Meaning |
|---|---|---|
| `DATA_ROOT` | `data/pretrain` | Parent directory of the processed datasets |
| `LATENT_DATA_EGODEX` | `$DATA_ROOT/egodex_latentaction` | EgoDex latent-action root; latent and action-free recipes |
| `LATENT_DATA_EGOVERSE_360` | `$DATA_ROOT/egoverse_360_latentaction` | EgoVerse 360p latent-action root |
| `LATENT_DATA_EGOVERSE_480` | `$DATA_ROOT/egoverse_480_latentaction` | EgoVerse 480p latent-action root |
| `HAND_DATA_EGODEX` | `$DATA_ROOT/egodex_handaction` | EgoDex hand-action root |
| `HAND_DATA_EGOVERSE_360` | `$DATA_ROOT/egoverse_mecka_bimanual_360_handaction` | EgoVerse 360p hand-action root |
| `HAND_DATA_EGOVERSE_480` | `$DATA_ROOT/egoverse_aria_scale_480_handaction` | EgoVerse 480p hand-action root |
| `WAN_CKPT_DIR` | `checkpoints/Wan2.1-I2V-14B-480P` | Wan DiT, T5, CLIP and VAE files |
| `TOKENIZER_DIR` | `checkpoints/umt5-xxl` | UMT5 tokenizer files |
| `PRETRAINED_MODEL_PATH` | Unset | Optional WE-Dream safetensors checkpoint |
| `OUTPUT_DIR` | `checkpoints/we-dream-latent`, `checkpoints/we-dream-hand`, or `checkpoints/we-dream-actionfree` | Recipe output directory |

> **Weight loading**
> - Unset `PRETRAINED_MODEL_PATH`: Wan initialization plus new state/action layers.
> - Set it: load matching WE-Dream weights; shape-mismatched layers retain their initialization. Wan components and the tokenizer are still needed during construction.
> - An existing checkpoint in `OUTPUT_DIR` resumes its optimizer and scheduler too.

</details>

## Recipe parameters

<details>
<summary>Common training parameters</summary>

> Each row gives two ways to set the same parameter: for example, `LEARNING_RATE=1e-5` before `sbatch`, or `learning_rate=1e-5` after the script. Use either; if both are supplied, the Hydra value takes precedence.

| Environment variable | Hydra key | Default | Meaning |
|---|---|---|---|
| `MAX_STEPS` | `max_steps` | `50000` | Optimizer steps |
| `PER_DEVICE_BS` | `per_device_train_batch_size` | `4` | Samples per GPU |
| `GRADIENT_ACCUMULATION_STEPS` | `gradient_accumulation_steps` | `1` | Microbatches per optimizer step |
| `LEARNING_RATE` | `learning_rate` | `3e-5` | Peak learning rate |
| `WARMUP_RATIO` | `warmup_ratio` | `0.03` | Fraction of steps used for warmup |
| `WEIGHT_DECAY` | `weight_decay` | `0.01` | AdamW weight decay |
| `SAVE_STEPS` | `save_steps` | `2000` | Checkpoint interval |
| `SAVE_TOTAL_LIMIT` | `save_total_limit` | `10` | Maximum retained checkpoints |
| `MAX_STATE_DIM` | `max_state_dim` | `1` | Dummy human state dimension |
| `MAX_ACTION_DIM` | `max_action_dim` | Latent/action-free: `32`; hand: `48` | Action dimension |
| `ACTION_ATTEND_VIDEO_RATIO` | `++action_head_cfg.config.action_attend_video_ratio` | `0.5` | Probability of enabling action-to-noisy-video attention on a training forward pass (`0`–`1`) |

> Global batch = nodes × GPUs per node × batch per GPU × gradient accumulation; the default is **128**.

</details>

<details>
<summary>Other training parameters</summary>

Other recipe settings can be overridden with the Hydra keys below:

| Hydra key | Default | Meaning |
|---|---|---|
| `train_architecture` | `full` | Full-parameter training |
| `bf16` / `tf32` | `true` / `true` | Training precision |
| `optim` | `adamw_torch` | Optimizer |
| `adam_beta1` / `adam_beta2` / `adam_epsilon` | `0.95` / `0.999` / `1e-8` | AdamW settings |
| `lr_scheduler_type` | `cosine` | LR schedule |
| `+training_args.max_grad_norm` | `1.0` | Gradient clipping |
| `seed` | `42` | Random seed |
| `num_frames` | `33` | Video frames per sample |
| `num_views` | `1` | Camera views |
| `image_resolution_width` / `image_resolution_height` | `320` / `176` | Training image size |
| `action_horizon` / `num_action_per_block` | `24` / `24` | Action sequence and block lengths |
| `num_frame_per_block` / `num_state_per_block` | `2` / `1` | Video latents and states per block |
| `max_chunk_size` / `frame_seqlen` | `4` / `220` | Maximum chunks and tokens per video latent |
| `use_global_metadata` | `false` | Read `meta/stats.json` and `meta/modality.json` from each dataset root |
| `dataset_shard_sampling_rate` | `0.1` | Fraction of anchors sampled from a resident shard |
| `+train_dataset.dataset_kwargs.num_steps_per_shard` | `10000` | Data time steps per shard; approximately 1,000 sampled anchors |
| `dataloader_num_workers` / `dataloader_pin_memory` | `1` / `false` | Data-loading workers per process and pinned memory |
| `training_patches.compile_attention` | FSDP2: `true`; ZeRO-3: `false` | Compile the attention path |
| `training_patches.compile_mode` | FSDP2: `reduce-overhead`; ZeRO-3: `default` | Compilation mode |

> The three dataset roots use `dataset_weight=1.0` with length-based balancing. Action-free training reads the latent datasets' video/language fields and disables action supervision. Language dropout is zero.

> **Statistics:** `use_global_metadata=false` reads each dataset's metadata. EgoDex, EgoVerse 360p and 480p have distinct tags and separate bounds; same-tag roots share merged bounds. `true` requires per-tag presets under `groot/vla/data/metadata/`, which are not included.

> **Scaling up:** For larger datasets and more nodes (e.g., 19 × 8 GPUs, global batch 608), start from `LEARNING_RATE=6e-5`, `dataset_shard_sampling_rate=0.05`, and `training_patches.compile_attention=false`. If communication memory is limiting, also try `NCCL_ALGO=Ring` and `NCCL_BUFFSIZE=1048576` (1 MiB); throughput depends on hardware. Keep `num_steps_per_shard=10000`.

</details>

## Use the trained checkpoint

[Export an FSDP2 checkpoint to safetensors](CHECKPOINTS.md#export-fsdp2-checkpoints-for-finetuning) before loading it for [G1 post-training](G1_FINETUNE.md). The published pretrained models are already exported and can be loaded directly.
