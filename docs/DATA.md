# Processed datasets

## Downloads and paths

### Pretraining data

| Dataset | Latent-action download | Hand-action download |
|---|---|---|
| EgoDex | [Latent actions](https://modelscope.ai/datasets/Boqian_Li/egodex_latentaction) | [Hand actions](https://modelscope.ai/datasets/Boqian_Li/egodex_handaction) |
| EgoVerse 360p | [Latent actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_360_latentaction) | [Hand actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_mecka_bimanual_360_handaction) |
| EgoVerse 480p | [Latent actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_480_latentaction) | [Hand actions](https://modelscope.ai/datasets/Boqian_Li/egoverse_aria_scale_480_handaction) |

The datasets include latent-action or hand-action labels for pretraining. Action-free training uses the latent datasets' video and language fields. See [latent-action extraction](LATENT_ACTION.md) and the [hand-action format](HAND_ACTION.md) for the label definitions; raw-data conversion and filtering pipelines are not included. EgoWE is not part of the public data release and is not required by the supplied 2kh recipes.

### Download and unpack commands

Open each dataset link you need, sign in to **ModelScope.ai**, and request access; requests are approved automatically. Use a token from the same account ([access tokens](https://modelscope.ai/my/myaccesstoken)).

```bash
python -m pip install modelscope-hub==0.4.6
read -rsp "ModelScope.ai token: " MODELSCOPE_API_TOKEN
export MODELSCOPE_API_TOKEN

python scripts/data/download_pretrain_dataset.py egodex_latentaction
```

Replace `egodex_latentaction` with the datasets needed for your recipe:

```text
# Latent / action-free
egodex_latentaction
egoverse_360_latentaction
egoverse_480_latentaction

# Hand-action
egodex_handaction
egoverse_mecka_bimanual_360_handaction
egoverse_aria_scale_480_handaction
```

> Downloads verify files; rerun the same command to resume. Loose-file downloads default to **128** workers, set by `MAX_WORKERS` or `--workers`; the latter takes precedence. The download directory defaults to `data/pretrain`; if changed with `--data-root`, set the same `DATA_ROOT` for training.

### Post-training data

The [post-training dataset](https://huggingface.co/datasets/we-dream/g1-post-training-dataset) contains 563 episode segments (5.07 hours), with robot demonstration videos, Parquet files and GEAR metadata. It can be used directly for post-training and recorded-data inference, with no additional conversion.

Accept the access terms on the dataset page, then log in with a [read token](https://huggingface.co/settings/tokens) from the same account and download:

```bash
hf auth login

hf download we-dream/g1-post-training-dataset \
  --repo-type dataset \
  --local-dir data/g1_sonic_lerobot_we-dream-release
```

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

> Dataset tags must match the metadata. Human data uses zero placeholder states; the released data is at 30 Hz, and training images are 320×176. Resample videos and labels together when changing the frame rate.

## Read a processed sample (optional)

```bash
python examples/read_prepared_dataset.py --root data/pretrain/egodex_latentaction
python examples/read_prepared_dataset.py --root data/g1_sonic_lerobot_we-dream-release --state-dim 45 --action-dim 80
```

Quickly check one episode's metadata and state/action dimensions without loading a model.

## Language prompts

> EgoDex and EgoVerse 480 prompts receive an `a human` prefix; EgoVerse 360 already contains a subject and does not.
