# Processed datasets

## Downloads and paths

### Pretraining data

The [Hugging Face data index](https://huggingface.co/datasets/we-dream/pretraining-data) links to the six processed datasets below. The data files are hosted on ModelScope.

| Dataset | Latent-action download | Hand-action download |
|---|---|---|
| EgoDex | [Latent actions](https://modelscope.ai/datasets/Boqian_Li/egodex_latentaction) | [Hand actions](https://modelscope.ai/datasets/Boqian_Li/egodex_handaction) |
| EgoVerse 360p | [Latent actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_360_latentaction) | [Hand actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_mecka_bimanual_360_handaction) |
| EgoVerse 480p | [Latent actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_480_latentaction) | [Hand actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_aria_scale_480_handaction) |

The datasets include latent-action or hand-action labels for pretraining. Action-free training uses the latent datasets' video and language fields. See [latent-action extraction](LATENT_ACTION.md) and the [hand-action format](HAND_ACTION.md) for the label definitions; raw-data conversion and filtering pipelines are not included. EgoWE is not part of the public data release and is not required by the supplied 2k recipes.

### Download and unpack commands

Open each dataset link you need, sign in to **ModelScope.ai**, and request access; requests are approved automatically. Use a token from the same account ([access tokens](https://modelscope.ai/my/myaccesstoken)).

```bash
python -m pip install modelscope-hub==0.4.6
read -rsp "ModelScope.ai token: " MODELSCOPE_API_TOKEN
export MODELSCOPE_API_TOKEN
```

> Downloads verify SHA256 and produce the training directories below. Rerun the command to resume. EgoDex archives are unpacked and removed one at a time; EgoVerse downloads directly. Both 480p releases include the video seek fix.

```bash
# Download all six datasets
python scripts/data/download_pretrain_dataset.py all

# Download one dataset
python scripts/data/download_pretrain_dataset.py <dataset>
```

Replace `<dataset>` with one of:

```text
egodex_latentaction
egoverse_360_latentaction
egoverse_480_latentaction
egodex_handaction
egoverse_mecka_bimanual_360_handaction
egoverse_aria_scale_480_handaction
```

> `MAX_WORKERS` defaults to **128** concurrent loose-file downloads; `--workers` overrides it. `--data-root` defaults to `data/pretrain`; if changed, use the same `DATA_ROOT` when training. Use the ModelScope.ai links above; the downloader defaults to the `.ai` endpoint.

### G1 real-robot data

The G1 dataset includes videos, Parquet files, and GEAR metadata for [post-training](G1_FINETUNE.md#post-train-on-g1). It is ready to use without raw-data conversion.

| Robot dataset | Processed-data download | Local destination |
|---|---|---|
| G1 dataset | [Hugging Face](https://huggingface.co/datasets/we-dream/posttrain-g1-0824-neckclean-merged) | `data/g1_sonic_lerobot_we-dream-release/` |

Open the dataset page and accept its access conditions, then authenticate and download:

```bash
hf auth login
hf download we-dream/posttrain-g1-0824-neckclean-merged \
  --repo-type dataset \
  --local-dir data/g1_sonic_lerobot_we-dream-release
```

The `hf` command is provided by `huggingface_hub`.

### Default relative paths

These paths match the launchers. Override `DATA_ROOT` for pretraining or `G1_DATA_ROOT` for finetuning; each dataset root must directly contain `meta/`, `data/` and `videos/`.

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

> Latent-action and hand-action roots are separate processed datasets; their episode counts and IDs need not match.

> The dataset tags above are format identifiers and must match processed metadata. They are separate from package/environment names. Human dummy state is zero; the released timebase is 30 Hz. Training preprocesses video to 320×176. Do not change only the FPS label to simulate resampling.

## Read a processed sample (optional)

```bash
python examples/read_prepared_dataset.py --root data/pretrain/egodex_latentaction
python examples/read_prepared_dataset.py --root data/g1_sonic_lerobot_we-dream-release --state-dim 45 --action-dim 80
```

Quickly check one episode's metadata and state/action dimensions without loading a model.

## Language prompts

> EgoDex and EgoVerse 480 prompts receive an `a human` prefix; EgoVerse 360 already contains a subject and does not. `<DREAM>`, `<LAPA>` and `<COTRAIN>` are routing markers in the transform, not text to add manually to dataset annotations.
