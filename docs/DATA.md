# Processed datasets

## Downloads and paths

### Pretraining data

| Dataset | Latent-action download | Hand-action download |
|---|---|---|
| EgoDex | [Latent actions](https://modelscope.ai/datasets/Boqian_Li/egodex_latentaction) | [Hand actions](https://modelscope.ai/datasets/Boqian_Li/egodex_handaction) |
| EgoVerse 360p | [Latent actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_360_latentaction) | [Hand actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_mecka_bimanual_360_handaction) |
| EgoVerse 480p | [Latent actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_480_latentaction) | [Hand actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_aria_scale_480_handaction) |

The latent-action and hand-action variants above are processed, ready-to-train versions of **EgoDex and EgoVerse** for reproducing the public-data pretraining recipes. EgoVerse is stored in separate 360p and 480p roots. Action-free pretraining uses the processed latent-action roots' video and language fields. EgoVerse latent data includes robot videos; hand-action data excludes embodiments without hand tracking.

Raw human-data conversion, filtering and full preprocessing pipelines are outside this release. We provide a [minimal LAM extraction example](LATENT_ACTION.md) and a [hand-action definition with coordinate conventions](HAND_ACTION.md) as references. EgoWE is an in-house dataset and is not distributed; the public-data pretraining recipes do not require it.

### Download and unpack

Open each dataset link you need, sign in to **ModelScope.ai**, and request access; requests are approved automatically. Use a token from the same account ([access tokens](https://modelscope.ai/my/myaccesstoken)).

```bash
python -m pip install modelscope-hub==0.4.6
read -rsp "ModelScope.ai token: " MODELSCOPE_API_TOKEN
export MODELSCOPE_API_TOKEN
```

Each command below downloads a verified snapshot, checks SHA256, and produces the default training directory. EgoDex tar chunks are unpacked and removed one at a time; interrupted downloads can be resumed by rerunning the same command. EgoVerse files are downloaded directly. Both 480p releases include the video seek fix.

**EgoDex — latent actions**

```bash
python scripts/data/download_pretrain_dataset.py egodex_latentaction
```

**EgoVerse 360p — latent actions**

```bash
python scripts/data/download_pretrain_dataset.py egoverse_360_latentaction
```

**EgoVerse 480p — latent actions**

```bash
python scripts/data/download_pretrain_dataset.py egoverse_480_latentaction
```

**EgoDex — hand actions**

```bash
python scripts/data/download_pretrain_dataset.py egodex_handaction
```

**EgoVerse MECKA 360p — hand actions**

```bash
python scripts/data/download_pretrain_dataset.py egoverse_mecka_bimanual_360_handaction
```

**EgoVerse Aria/Scale 480p — hand actions**

```bash
python scripts/data/download_pretrain_dataset.py egoverse_aria_scale_480_handaction
```

Optional: `--data-root data/pretrain` changes the parent directory; `--workers 8` sets loose-file download concurrency. If you change the parent, use the same `DATA_ROOT` when training. These repositories are hosted on ModelScope.ai; use the `.ai` links and endpoint above.

### G1 real-robot data

The planned G1 release provides real-robot data as a ready-to-train finetuning example, including parquet episodes, videos and GEAR metadata with normalization statistics. Use it with a [released pretrained model](CHECKPOINTS.md#we-dream-pretrained-models) to follow the [G1 finetuning quick start](G1_FINETUNE.md#processed-example-dataset). Raw recording conversion is not needed for this download.

| Robot dataset | Processed-data download | Local destination |
|---|---|---|
| G1 SONIC (neck enabled) | **TODO: public download link** | `data/g1_sonic_lerobot_we-dream-release/` |

### Default relative paths

The paths below are the launcher defaults for the release. These are repository-relative download locations, not required names in the data format. `DATA_ROOT` changes the pretraining parent directory; `G1_DATA_ROOT` changes the G1 dataset root. Each selected root must directly contain `meta/`, `data/` and `videos/`.

```text
data/
  pretrain/
    egodex_latentaction/
    egoverse_360_latentaction/
    egoverse_480_latentaction/
    egodex_handaction/
    egoverse_mecka_bimanual_360_handaction/
    egoverse_aria_scale_480_handaction/
  g1_sonic_lerobot_we-dream-release/
```

## Dataset layout

Each root contains LeRobot-v2-style parquet/video files plus GEAR metadata:

```text
meta/
  info.json                 # FPS, dimensions, splits and data/video path templates
  modality.json             # logical keys -> parquet slices / video stream
  embodiment.json           # embodiment_tag
  stats.json                # state/action normalization statistics
  tasks.jsonl
  episodes.jsonl
data/chunk-000/episode_000000.parquet
videos/chunk-000/observation.images.front/episode_000000.mp4
```

G1 uses `observation.images.head`. `data_path`, `video_path` and `chunks_size` in `meta/info.json` locate files relative to each dataset root; `episode_chunk = episode_index // chunks_size`. Parquet rows store `observation.state`, `action`, `annotation.task`, `timestamp`, `episode_index`, `frame_index`, `index` and `task_index`. `modality.json` maps logical names such as `action.latent` to slices of those physical columns.

| Recipe | Logical video/state/action | Dimensions | Embodiment tags |
|---|---|---|---|
| Latent / action-free | `video.front`, `state.proprio`, `action.latent` | 1 / 32 | `dream_pretrain_egodex`, `dream_pretrain_egoverse_360`, `dream_pretrain_egoverse_480` |
| Hand | `video.front`, `state.proprio`, `action.hand_pose` | 1 / 48 | `hand_pretrain_egodex`, `hand_pretrain_egoverse_360`, `hand_pretrain_egoverse_480` |
| G1 neck | `video.head`, qpos/hand/neck, hand/neck/token | 45 / 80 | `g1_sonic_neck` |

Latent-action and hand-action roots are separate processed datasets; their episode counts and IDs need not match.

The dataset tags above are format identifiers and must match processed metadata. They are separate from package/environment names. Human dummy state is zero; the released timebase is 30 Hz. Training preprocesses video to 320×176. Do not change only the FPS label to simulate resampling.

## Read a processed sample

```bash
python examples/read_prepared_dataset.py --root data/pretrain/egodex_latentaction
python examples/read_prepared_dataset.py --root data/g1_sonic_lerobot_we-dream-release --state-dim 45 --action-dim 80
```

This standalone inspection tool reads metadata and up to eight rows from one parquet episode, without constructing the model. Training launchers do not call this tool: training uses `groot/vla/data/dataset/lerobot_sharded.py`, with logical modality slicing and transforms configured under `groot/vla/configs/data/we_dream/`.

## Normalization and sampling

Nonconstant state/action dimensions use q99 normalization:

```text
normalized = clip(2 * (x - q01) / (q99 - q01) - 1, -1, 1)
```

Deployment must use the finetuned checkpoint's saved metadata for inverse normalization. `use_global_metadata=false` selects metadata from the datasets actually loaded; it does not mean separate statistics per task. Roots sharing an embodiment tag share merged bounds (`q01=min(root q01)`, `q99=max(root q99)`), not exact pooled quantiles. Different tags have separate metadata.

The generic GEAR converter scans all parquet files for statistics. Declaring train/validation splits alone does **not** make those statistics train-only. For held-out validation, compute normalization statistics from the training subset and reuse them on validation. The provided G1 example treats its input as an already selected training set.

Shuffle episode/index order **before assigning final LeRobot episode IDs** to mix nearby tasks and recording sessions inside resident shards. Runtime random shard/anchor sampling is a separate operation and does not fix highly clustered episode numbering. Preserve the shuffle seed and remap metadata, parquet and video consistently; the [G1 workflow](G1_FINETUNE.md) records this mapping.

EgoDex and EgoVerse 480 prompts receive an `a human` prefix; EgoVerse 360 already contains a subject and does not. `<DREAM>`, `<LAPA>` and `<COTRAIN>` are routing markers in the transform, not text to add manually to dataset annotations.
