# FastWAM G1 SONIC 基线

本运行手册将 FastWAM 接入到与 DreamZero 相同的 0422 G1 SONIC 契约：

- camera：来自原始 `color/` 的单头 RGB 摄像头
- state：43 维，`states.qpos[29] + states.hand_joints[14]`
- action：78 维，`actions.hand_joints[14] + actions.token[64]`
- horizon：24 个动作步，配合 `num_frames=25` 和 `action_video_freq_ratio=3` 得到 9 个视频帧
- image size：`[3, 192, 320]`

FastWAM 使用 `192x320` 而非 DreamZero 的 `176x320`，因为 Wan2.2 VAE 在空间维度上下采样 16 倍，并且视频 DiT 之后还会施加 `2x2` 的 latent patch。因此输入的高/宽必须能被 32 整除。`176x320` 会变成 latent `11x20`，无效；`192x320` 会变成 latent `12x20`。

提示词的唯一真实来源仍保留在 DreamZero 仓库根目录：

```bash
scripts/data/g1_sonic_multitask_mapping.json
```

FastWAM 不重复维护提示词。原始数据集会从根目录的 mapping JSON 中读取任务文本；转换后的 LeRobot 路径仍作为可选的备选。

## 模型与缓存布局

FastWAM 的模型文件统一集中在：

```bash
$FASTWAM_CHECKPOINT_DIR
```

当前布局：

```text
$FASTWAM_CHECKPOINT_DIR/
  fastwam_release/
    robotwin_uncond_3cam_384.pt
    robotwin_uncond_3cam_384_dataset_stats.json
  Wan-AI/
    Wan2.2-TI2V-5B/
      diffusion_pytorch_model-*.safetensors
      models_t5_umt5-xxl-enc-bf16.pth
    Wan2.1-T2V-1.3B/
      google/umt5-xxl/
  ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
  hf_home/
```

在执行 FastWAM 命令之前，请使用 FastWAM 的环境垫片：

```bash
cd /scratch/project/prj-02-spatial-intelligence/jwang/code/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
```

它会设置：

```bash
DIFFSYNTH_MODEL_BASE_PATH="$FASTWAM_CHECKPOINT_DIR"
HF_HOME="$FASTWAM_CHECKPOINT_DIR/hf_home"
HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
TRITON_CACHE_DIR="$FASTWAM_CHECKPOINT_DIR/cache/triton"
TORCH_HOME="$FASTWAM_CHECKPOINT_DIR/cache/torch"
XDG_CACHE_HOME="$FASTWAM_CHECKPOINT_DIR/cache/xdg"
```

## 新增文件

- `src/fastwam/datasets/g1_sonic_raw_dataset.py`：原始 0422 JSON/JPG 数据集，输出与 FastWAM 一致的 batch 契约。
- `configs/data/g1_sonic_raw.yaml`：单摄像头的原始 G1 SONIC 数据集配置。
- `configs/task/g1_sonic_raw_1cam_320x192_24a.yaml`：原始训练任务配置。
- `configs/data/g1_sonic.yaml`：可选的、已转换的 LeRobot `RobotVideoDataset` 配置。
- `configs/task/g1_sonic_1cam_320x192_24a.yaml`：可选的、已转换的训练任务配置。
- `scripts/train_g1_sonic.sh`：训练包装脚本，支持 raw/LeRobot 数据集根目录的发现以及冒烟测试模式。
- `scripts/fastwam_env.sh`：FastWAM 专用的环境垫片，集中管理模型/缓存路径。
- `scripts/open_loop_g1_sonic.py`：针对原始或已转换数据的开环动作 MSE 评估器。
- `src/fastwam/models/wan22/fastwam.py`：对发布版 checkpoint 的形状感知加载，可处理不同的 action/state 维度。

## 数据

主要基线现在直接使用原始 0422：

```text
$FASTWAM_G1_SONIC_RAW_ROOT/
  pick_place_1/episode_*/data.json
  pick_place_1/episode_*/color/frame_*.jpg
  ...
```

原始 loader 会读取：

```text
state  = states.qpos[29] + states.hand_joints[14]
action = actions.hand_joints[14] + actions.token[64]
image  = color/*.jpg
task   = scripts/data/g1_sonic_multitask_mapping.json
```

转换为 LeRobot 格式是可选的。如果你想与转换后的适配器进行比较，请在 DreamZero 仓库根目录运行：

```bash
set -a
source .env
set +a

INPUT_ROOT="$FASTWAM_G1_SONIC_RAW_ROOT" \
OUTPUT_ROOT="$FASTWAM_G1_SONIC_DATA_ROOTS_DIR" \
MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON" \
TRAIN_RATIO=0.9 VAL_RATIO=0.1 TEST_RATIO=0.0 \
bash scripts/data/convert_g1_sonic_multitask.sh
```

如果想快速做一次转换的健全性检查：

```bash
set -a
source .env
set +a

INPUT_ROOT="$FASTWAM_G1_SONIC_RAW_ROOT" \
OUTPUT_ROOT="${FASTWAM_G1_SONIC_DATA_ROOTS_DIR}_smoke" \
MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON" \
MAX_EPISODES=1 \
TRAIN_RATIO=0.9 VAL_RATIO=0.1 TEST_RATIO=0.0 \
bash scripts/data/convert_g1_sonic_multitask.sh
```

可选的转换后预期布局：

```text
<OUTPUT_ROOT>/<task>/
  data/chunk-000/episode_000000.parquet
  videos/chunk-000/observation.images.head/episode_000000.mp4
  meta/info.json
  meta/tasks.jsonl
  meta/episodes.jsonl
  meta/stats.json
```

## FastWAM 配置

请把上游 FastWAM 的 `README.md` 作为依赖参考，但对于这个 G1 SONIC 基线，请优先使用本节中的命令。主要差别在于我们使用 `uv` 与 `scripts/fastwam_env.sh`，将 virtualenv、Hugging Face 缓存、DiffSynth/Wan 资源、Triton 缓存以及 wandb 缓存都从 `$HOME` 中迁出，放到仓库级 `.env` 中由项目控制的路径下。

本仓库现有的本地 uv 环境：

```bash
cd /scratch/project/prj-02-spatial-intelligence/jwang/code/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
```

如有需要，可重建：

```bash
cd /scratch/project/prj-02-spatial-intelligence/jwang/code/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
uv venv "$FASTWAM_UV_ENV" --python 3.10
UV_HTTP_TIMEOUT=120 uv pip install --python "$FASTWAM_UV_ENV/bin/python" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.7.1+cu128" "torchvision==0.22.1+cu128"
UV_HTTP_TIMEOUT=120 uv pip install --python "$FASTWAM_UV_ENV/bin/python" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -e .
```

原版 FastWAM README 中的等价命令：

```bash
cd baselines/FastWAM
pip install -e .
```

下载发布版的 RobotWin FastWAM checkpoint：

```bash
source scripts/fastwam_env.sh
huggingface-cli download yuanty/fastwam \
  robotwin_uncond_3cam_384.pt \
  robotwin_uncond_3cam_384_dataset_stats.json \
  --local-dir "$FASTWAM_RELEASE_DIR"
```

准备从 Wan2.2 初始化的 ActionDiT backbone：

```bash
source scripts/fastwam_env.sh

python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output "$FASTWAM_ACTION_DIT_BACKBONE" \
  --device cuda \
  --dtype bfloat16
```

## 文本嵌入缓存

从原始 0422 任务 mapping 生成文本嵌入：

```bash
source scripts/fastwam_env.sh

python scripts/precompute_text_embeds.py \
  task=g1_sonic_raw_1cam_320x192_24a \
  model.redirect_common_files="$FASTWAM_REDIRECT_COMMON_FILES" \
  +overwrite=false
```

缓存会写入：

```bash
./data/text_embeds_cache/g1_sonic
```

如果你想改用转换后的 LeRobot 路径，请使用：

```bash
python scripts/precompute_text_embeds.py \
  task=g1_sonic_1cam_320x192_24a \
  model.redirect_common_files="$FASTWAM_REDIRECT_COMMON_FILES" \
  "data.train.dataset_dirs=[/path/to/task1,/path/to/task2]" \
  "data.val.dataset_dirs=[/path/to/task1,/path/to/task2]" \
  +overwrite=false
```

## 与 DreamZero G1 SONIC 的对齐

这个 FastWAM 基线在重要的训练契约上有意与 `docs/G1_SONIC_GUIDE.md` 保持一致：

- train mode：full finetune，不使用 LoRA
- action/state 契约：`action=78`，`state=43`
- 单头摄像头，分辨率 `192x320`
- 24 步动作 horizon

DreamZero 的 `scripts/train/g1_sonic_training.sh` 使用 `train_architecture=full`、`save_lora_only=false` 以及 Deepspeed ZeRO-3。FastWAM 目前没有实现 LoRA/PEFT 适配器。其训练器会冻结 VAE/文本侧模块，训练 FastWAM 的 DiT/MoT 分支以及 `proprio_encoder`，因此这是 FastWAM 原生最接近 full finetune 的等价方案。

包装脚本明确强制了这一点：

```bash
FINETUNE_MODE=full
```

任何其他取值，包括 `FINETUNE_MODE=lora`，都会直接报错退出。

FastWAM G1 SONIC 固定使用 Deepspeed ZeRO-2：

```bash
DEEPSPEED_STAGE=2
```

不要把这个基线切换到 ZeRO-1 或 ZeRO-3。在本集群上，稳定的 ZeRO-2 路径是通过 `ZERO2_CONFIG_VARIANT=offload` 启用 CPU optimizer offload，与可用的 project6 风格的 ZeRO-2 offload 设置一致。

## 训练

原始数据冒烟测试：

```bash
<!-- Historical resource-allocation detail omitted. -->
```

原始数据 full finetune：

```bash
<!-- Historical resource-allocation detail omitted. -->
```

常用覆盖项：

```bash
MAX_STEPS=10000 SAVE_EVERY=500 EVAL_EVERY=1000 BATCH_SIZE=2 NUM_WORKERS=8 bash scripts/train_g1_sonic.sh
<!-- Historical resource-allocation detail omitted. -->
DATA_ROOT=/path/to/one/task bash scripts/train_g1_sonic.sh
DATA_ROOTS=/path/task1:/path/task2 bash scripts/train_g1_sonic.sh
DATA_FORMAT=lerobot bash scripts/train_g1_sonic.sh
ZERO2_CONFIG_VARIANT=offload bash scripts/train_g1_sonic.sh
RESUME= bash scripts/train_g1_sonic.sh
```

默认的运行目录是：

```bash
./runs/g1_sonic_raw_1cam_320x192_24a/<timestamp>
```

训练会把 `dataset_stats.json` 写入运行目录。验证数据集会复用这些统计量。

## Checkpoint 加载

发布版 RobotWin checkpoint 的 action/state 边界与 G1 SONIC 不同。FastWAM 现在已支持形状感知地加载 checkpoint：

- 形状匹配的 MoT/video/action transformer 权重会被加载
- 形状不匹配的 action 输入/输出层会被跳过
- 形状不匹配的 `proprio_encoder` 权重会被跳过
- 跳过的/缺失的/未识别的 key 摘要会被记录到日志

从 `robotwin_uncond_3cam_384.pt` 初始化 G1 SONIC 时，这是预期行为。

## 开环评估

当需要把评估 checkpoint 分享给另一台机器或队友时，除非他们要继续训练，否则不要发送完整的 DeepSpeed `state/step_*` 训练状态目录。对于评估而言，最小的 FastWAM 工件是：

- `.pt` 权重 checkpoint，例如 `checkpoints/weights/step_002300.pt`
- 同一训练运行目录下匹配的 `dataset_stats.json`
- 这份 FastWAM 代码/配置状态，加上 `scripts/fastwam_env.sh` 中常规的 FastWAM 模型/缓存设置
- 评估数据集和提示词 mapping，通常是原始 0422 加上 `scripts/data/g1_sonic_multitask_mapping.json`

仅有 `.pt` checkpoint 足以提供模型权重，但单凭它本身还不够，因为 G1 SONIC 的 state/action 归一化来自 `dataset_stats.json`。使用 RobotWin 的统计量或来自不同运行的统计量，会导致 action MSE 和反归一化的 SONIC 动作错误。

### 使用共享的 step 005300 包

Google Drive 文件夹 `Baselines_Jionghao/FastWAM` 包含当前 G1 SONIC 基线的评估包：

```text
step_005300.pt
dataset_stats.json
checksums.sha256
README_step_005300.txt
```

在配置环境时，不要只依赖上游 README。请按照上文 `FastWAM Setup` 中的 `uv` 命令安装 FastWAM 包，然后在评估前始终 source `scripts/fastwam_env.sh`，以保证 Wan/HF/缓存路径与本基线一致。

把该文件夹下载到拥有此仓库的机器上之后，把评估指向下载到的文件：

```bash
cd /scratch/project/prj-02-spatial-intelligence/jwang/code/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

BUNDLE=/path/to/downloaded/Baselines_Jionghao/FastWAM
CKPT="$BUNDLE/step_005300.pt"
STATS="$BUNDLE/dataset_stats.json"
DATA_ROOT=/scratch/project/prj-02-spatial-intelligence/jwang/dataset/RealWorld/0422
MAPPING_JSON=/scratch/project/prj-02-spatial-intelligence/jwang/code/DreamZero-private/scripts/data/g1_sonic_multitask_mapping.json
```

可选地校验下载到的文件。校验和文件是基于原始绝对路径生成的，所以在下载到的 bundle 内进行校验之前，先把这些路径前缀去掉：

```bash
cd "$BUNDLE"
sed 's#.*/##' checksums.sha256 | sha256sum -c -
```

随后用下面的命令运行独立窗口评估或顺序评估。该 bundle 不包含原始 0422 数据，也不包含 Wan 模型资源；这些必须已经在本地存在、从训练机器拷贝过来，或通过常规的 FastWAM 设置流程下载得到。

给定一个 checkpoint 和一个 stats 文件：

```bash
cd /scratch/project/prj-02-spatial-intelligence/jwang/code/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

CKPT=/path/to/checkpoints/weights/step_XXXXXX.pt
STATS=/path/to/run_dir/dataset_stats.json
DATA_ROOT=/scratch/project/prj-02-spatial-intelligence/jwang/dataset/RealWorld/0422
MAPPING_JSON=/scratch/project/prj-02-spatial-intelligence/jwang/code/DreamZero-private/scripts/data/g1_sonic_multitask_mapping.json
```

评估独立的开环窗口：

```bash
python scripts/open_loop_g1_sonic.py \
  --checkpoint "$CKPT" \
  --data-format raw \
  --dataset-roots-dir "$DATA_ROOT" \
  --task-mapping-json "$MAPPING_JSON" \
  --dataset-stats "$STATS" \
  --device cuda:0 \
  --num-samples 200 \
  --output-dir ./evaluate_results/g1_sonic_open_loop
```

FastWAM 的推理是 action-chunk 推理。训练窗口使用 25 个原始时间步、9 个视频帧、24 个动作，但 `infer_action(...)` 本身只接受当前的头部 RGB 帧、当前的 43 维 state 以及提示词，然后预测一个 `[24, 78]` 的 SONIC 动作 chunk。在每次策略调用内部，FastWAM 会预先填充视频分支的 K/V 缓存，并基于该缓存对 action 分支做去噪。

对于部署式的离线测试，请使用顺序模式：

```bash
python scripts/open_loop_g1_sonic.py \
  --eval-mode sequential \
  --checkpoint "$CKPT" \
  --data-format raw \
  --dataset-roots-dir "$DATA_ROOT" \
  --task-mapping-json "$MAPPING_JSON" \
  --dataset-stats "$STATS" \
  --device cuda:0 \
  --rollout-episodes 1 \
  --rollout-steps 20 \
  --loop-stride 1 \
  --exec-index 0 \
  --output-dir ./evaluate_results/g1_sonic_receding_loop
```

Slurm 冒烟辅助脚本：

```bash
SLURM_ACCOUNT_NAME=prj-02-spatial-intelligence \
SLURM_QOS_NAME=scavenger \
TIME_LIMIT=00:30:00 \
CHECKPOINT=/path/to/checkpoints/weights/step_XXXXXX.pt \
DATASET_STATS=/path/to/dataset_stats.json \
DATASET_ROOTS_DIR=/scratch/project/prj-02-spatial-intelligence/jwang/dataset/RealWorld/0422 \
TASK_MAPPING_JSON=/scratch/project/prj-02-spatial-intelligence/jwang/code/DreamZero-private/scripts/data/g1_sonic_multitask_mapping.json \
EVAL_MODE=sequential \
ROLLOUT_EPISODES=1 \
ROLLOUT_STEPS=3 \
NUM_INFERENCE_STEPS=5 \
bash scripts/submit_g1_sonic_eval_slurm.sh
```

评估器会对 78 维动作做反归一化，并报告：

- 总体 MSE
- `hand_joints` 在 `[0:14]` 维上的 MSE
- `token` 在 `[14:78]` 维上的 MSE
- 每个维度的 MSE
- 顺序模式还会报告 `pred_chunk[exec_index]` 的执行动作 MSE

### 文本缓存与可分享工件

`data/text_embeds_cache/g1_sonic/` 下预先计算的文本嵌入是当前训练路径所必需的。训练时设置了 `model.load_text_encoder=false`，因此数据集必须为每个提示词提供缓存好的 `context/context_mask` 张量。重新构建它们的命令：

```bash
python scripts/precompute_text_embeds.py \
  task=g1_sonic_raw_1cam_320x192_24a \
  +overwrite=false
```

当前的开环评估器并不需要这个缓存。`scripts/open_loop_g1_sonic.py` 会覆盖为 `model.load_text_encoder=true`，并在调用 `infer_action(...)` 之前在线编码提示词。这意味着评估需要 Wan 的文本资源，而不是这些较小的文本缓存文件。

对于 checkpoint 分享而言，不适合放入 git、可能需要单独传输的工件包括：

- 评估必需：finetune 后的 `.pt` 权重 checkpoint 以及匹配的 `dataset_stats.json`
- 离线原始数据集评估必需：原始 0422 数据集，除非评估方已经有
- 不依赖网络下载的提示词式评估必需：`checkpoints/Wan-AI/` 下的 Wan VAE、Wan 文本编码器以及 UMT5 tokenizer 文件
- 评估可选：`data/text_embeds_cache/g1_sonic/`；仅当使用基于 context-cache 的推理路径而非提示词编码时有用
- 评估非必需：DeepSpeed `checkpoints/state/step_*` 目录、发布版 `fastwam_release/` checkpoint、`ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt`、`.uv_fastwam/`、`runs/`、日志以及缓存目录

已上传的 Google Drive 评估 bundle 当前包含 finetune 后的 `.pt`、匹配的 `dataset_stats.json`、checksums 以及一份简短的 README。拥有该仓库、原始数据和 Wan 资源的队友可以基于该 bundle 运行评估。

输出：

```text
<output-dir>/mse.txt
<output-dir>/all_action_dims.png
<output-dir>/pred_chunks.npy        # [N, 24, 78]
<output-dir>/gt_chunks.npy          # [N, 24, 78]
<output-dir>/pred_actions.npy       # [N, 78], deployment-style executed action
<output-dir>/gt_actions.npy         # [N, 78]
<output-dir>/sonic_actions.jsonl    # JSONL with hand_joints/token split
<output-dir>/executed_mse.txt       # sequential mode
<output-dir>/executed_action_dims.png
```

## 健全性检查清单

数据：

```bash
test -f "$FASTWAM_G1_SONIC_RAW_ROOT/pick_place_1/episode_0/data.json"
test -f "$FASTWAM_G1_SONIC_RAW_ROOT/pick_place_1/episode_0/color/frame_000000.jpg"
```

经过 `G1SonicRawDataset` 预处理后的预期样本形状：

```text
video:   [3, 9, 192, 320]
action:  [24, 78]
proprio: [24, 43]
```

Checkpoint：

```bash
<!-- Historical resource-allocation detail omitted. -->
```

加载器应当只跳过形状不匹配的 action/proprio 边界层，并继续运行。

推理：

```bash
python scripts/open_loop_g1_sonic.py \
  --checkpoint ./runs/g1_sonic_raw_1cam_320x192_24a/<run_id>/checkpoints/weights/step_000002.pt \
  --data-format raw \
  --dataset-root "$FASTWAM_G1_SONIC_RAW_ROOT/pick_place_1" \
  --task-mapping-json "$FASTWAM_G1_SONIC_MAPPING_JSON" \
  --dataset-stats ./runs/g1_sonic_raw_1cam_320x192_24a/<run_id>/dataset_stats.json \
  --device cuda:0 \
  --num-samples 1 \
  --output-dir ./evaluate_results/g1_sonic_open_loop_smoke
```

## FAQ

文本缓存缺失：

```text
Missing text embedding cache: ...
```

执行：

```bash
python scripts/precompute_text_embeds.py \
  task=g1_sonic_raw_1cam_320x192_24a \
  model.redirect_common_files="$FASTWAM_REDIRECT_COMMON_FILES" \
  +overwrite=false
```

Checkpoint 形状不匹配：

对 G1 SONIC 来说这是预期行为。加载器应当记录被跳过的 key 并继续运行。如果直接崩溃，则说明 checkpoint 的 payload 格式不是 FastWAM `mot` checkpoint 格式，或者某个非边界层的形状发生了变化。

找不到 dataset stats：

对 G1 SONIC 的开环评估，请使用训练运行目录中的 `dataset_stats.json`，而不是 `robotwin_uncond_3cam_384_dataset_stats.json`。

显存不足：

先从这个开始：

```bash
<!-- Historical resource-allocation detail omitted. -->
```

确认整条流水线正常后，再把 batch size 和 GPU 数量调回去。
