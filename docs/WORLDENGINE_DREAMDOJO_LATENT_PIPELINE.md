# WorldEngine（Safari "Ara"）30Hz + DreamDojo 官方 LAM Latent 提取流程

本文档把 WorldEngine 人类示范采集（`*.mcap`）整理成可训练清单，并用 **DreamDojo 官方 LAM 权重**
提取 32-D `latent_action` 标签。

> 目标：不训练 LAM，仅下载官方 checkpoint 做离线提取。
>
> **核心思路**：WorldEngine 的视频是 mcap 内逐帧 **av1**，我们先导出成 per-episode mp4，之后整条
> latent 流程就和 **EgoDex（`--frame_source mp4`）完全相同**，直接复用现成脚本。
>
> ⚠ 已对齐厂家"交付格式" `batch_0605`：视频源用 `/image/camera/down/lview/image`（与 Hand
> Pipeline 统一），task 文本取 `/session.task_description`。全量数据从 R2
> `YOUR_DATA_BUCKET/batch_0605/` 用 rclone 分片「拉取-处理-删除」，只需把 `--mcap_root`
> 指向拉下来的分片目录。

---

## 1. 你将得到什么

- WorldEngine 结构索引：`data/worldengine/index/worldengine_index.jsonl`（**与 Hand Pipeline 共用**）
- 导出的 per-episode mp4 + mp4 索引：`data/worldengine/index/worldengine_index_mp4.jsonl`
- DreamDojo LAM latent：`data/worldengine/manifests/dreamdojo_latent_actions.parquet`
- 转换后的 LeRobot 训练集：`data/worldengine_latent_pretrain_lerobot/`

---

## 2. 数据与模型准备

### 2.1 WorldEngine mcap 数据

一条 `*.mcap` == 一个 episode，30 Hz。视频源用 **`/image/camera/down/lview/image`**（1280×720，
av1，headcam 去畸变+crop 后的结果），与 Hand Pipeline 保持一致（同一份导出 mp4 与索引）。
数据格式细节见 `WORLDENGINE_HAND_ACTION_PIPELINE.md` §1。

### 2.2 环境依赖（解析 mcap + 重编码）

```bash
source /mnt/beegfs/shared/use-miniforge.sh
conda activate /mnt/beegfs/scratch/boqianli/envs/dreamzero
pip install mcap mcap-protobuf-support protobuf
# 系统 ffmpeg 需带 libdav1d（解 av1）+ libx264（重编码）
```

### 2.3 LAM 权重与代码

- LAM 代码：`external/lam_project/`
- LAM checkpoint：`/mnt/beegfs/scratch/boqianli/DreamDojo/checkpoints/LAM_400k.ckpt`（约 8 GB）。
  从 [https://huggingface.co/nvidia/DreamDojo](https://huggingface.co/nvidia/DreamDojo) 下载
  `LAM_400k.ckpt`（`bash scripts/data/download_lam_checkpoint.sh`），需要 GPU 做提取。
  节点连不上外网时走国内镜像：`HF_ENDPOINT=https://hf-mirror.com bash scripts/data/download_lam_checkpoint.sh`。

---

## 3. 脚本总览

<!-- Historical resource-allocation table omitted. -->

> **最短路径**：Step 1 → Step 2 → Step 3 → Step 4 → Step 5 → Step 6

---

## 4. 端到端步骤

```bash
cd /mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private
ROOT=/mnt/beegfs/datasets/gt_wam_data/worldengine_data_sample   # ← 全量时改这里
```

### Step 1: 扫描 mcap 生成索引（与 Hand Pipeline 共用，已跑可跳过）

```bash
python scripts/data/index_worldengine_mcap.py \
  --mcap_root "$ROOT" \
  --output_json data/worldengine/index/worldengine_index.json \
  --output_jsonl data/worldengine/index/worldengine_index.jsonl \
  --mp4_root data/worldengine/videos_down_lview \
  --num_workers 0
```

### Step 2: 导出 per-episode MP4（av1 → h264，与 Hand Pipeline 共用）

```bash
python scripts/data/export_worldengine_videos.py \
  --index_jsonl data/worldengine/index/worldengine_index.jsonl \
  --output_dir data/worldengine/videos_down_lview \
  --output_index_jsonl data/worldengine/index/worldengine_index_mp4.jsonl \
  --video_topic /image/camera/down/lview/image \
  --codec h264 --preset veryfast --threads 4 \
  --num_workers 2 \
  --resume
```

- mcap 视频是逐帧 av1；脚本拼成 OBU 流后重编码为 h264。
- 必须 `--codec h264`：**OpenCV/decord 无法解码 av1**，LAM 提取（cv2.VideoCapture）+ 训练 loader
  都依赖 h264。
- 产出 EgoDex 兼容的 `worldengine_index_mp4.jsonl`（`mp4_path / mp4_exists / num_frames / 
  has_front_camera`），供 Step 3、Step 5 使用。

**编码提速**：h264 重编码是 CPU 瓶颈，**H100 / A100 无 NVENC**，无法 GPU 编码，只能用 CPU x264：

- `--preset veryfast`（默认）比 `fast` 快 2–3 倍；`ultrafast` 更快但文件更大。
- `--threads N` + `--num_workers M` 使 `N×M ≈ 核数`，避免抢核（8 核 2 episode → `--num_workers 2 --threads 4`）。
- `--scale_width W` 降分辨率是最大提速杠杆，且 **LAM 本来就会按训练分辨率 resize**，所以 latent 流程
  推荐直接降分辨率（如 `--scale_width 512` 或对齐 LAM 输入），既加速又减小体积。
- 全量：用 `--shard_idx/--num_shards` 横向扩展。

> **ffmpeg 不在 PATH 时**：部分节点无 `/usr/bin/ffmpeg`，脚本会自动回退到 `imageio_ffmpeg` 自带的静态
> ffmpeg（beegfs 上、所有节点可用），也可用 `--ffmpeg` / `export FFMPEG=...` 显式指定。

### Step 3: 用 LAM 提取 30Hz latent action（复用 EgoDex 脚本）

只调用 `encode()`，超参从 checkpoint 自动读取。

**单进程（调试）**：

```bash
python scripts/data/extract_dreamdojo_latent_actions.py \
  --index_jsonl data/worldengine/index/worldengine_index_mp4.jsonl \
  --frame_source mp4 \
  --lam_ckpt /mnt/beegfs/scratch/boqianli/DreamDojo/checkpoints/LAM_400k.ckpt \
  --output_parquet data/worldengine/manifests/dreamdojo_latent_actions.parquet \
  --device cuda:0 --resume
```

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/run_multi_gpu_lam_extraction.sh \
  --index_jsonl data/worldengine/index/worldengine_index_mp4.jsonl \
  --frame_source mp4
```

> 该 launcher 默认输出到 shard 目录；下游 convert 可直接读 shard 目录。多节点参考
> `EGODEX_DREAMDOJO_LATENT_PIPELINE.md` / `EGOVERSE_DREAMDOJO_LATENT_PIPELINE.md`（提交脚本、
> redistribute、merge 逻辑通用，只需把 `--index_jsonl` 换成 worldengine 的 mp4 索引）。

说明：

- `--frame_source mp4`：读 Step 2 导出的 mp4（与 EgoDex 完全一致）。
- 默认 `boundary_mode=drop`，episode 尾部约 2% 行会被 drop（正常）。
- `--resume` 支持续跑。

### Step 4: （可选）校验 latent

```bash
python -c "
import pyarrow.parquet as pq
t = pq.read_table('data/worldengine/manifests/dreamdojo_latent_actions.parquet')
print('rows', len(t), 'columns', t.column_names)
print('episodes', len(set(t.column('episode_uid').to_pylist())))
"
```

### Step 5: 转 LeRobot（symlink，极速）

```bash
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl data/worldengine/index/worldengine_index_mp4.jsonl \
  --latent_file data/worldengine/manifests/dreamdojo_latent_actions.parquet \
  --frame_source mp4 \
  --video_mode symlink \
  --output_root data/worldengine_latent_pretrain_lerobot \
  --video_key front \
  --fps 30 \
  --state_dim 1 \
  --chunk_size 1000 \
  --overwrite \
  --manifest_episode_batch 5000 \
  --task_text_fallback "human manipulation demonstration"
```

> 若 LAM 输出是 shard 目录（多 GPU），`--latent_file` 指向该目录；若先 merge 成单 parquet，
> 指向单文件（参考 EgoVerse 文档的 merge 逻辑）。

### Step 6: 生成 GEAR 元数据

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/worldengine_latent_pretrain_lerobot \
  --embodiment-tag dream_pretrain_worldengine \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"latent":[0,32]}' \
  --task-key annotation.task \
  --force true
```

> `dream_pretrain_worldengine` 已注册在 `groot/vla/data/schema/embodiment_tags.py` 与
> `convert_lerobot_to_gear.py` 的 `VALID_EMBODIMENT_TAGS`。训练时还需在
> `dreamzero_cotrain.py` 给该 tag 加 projector 映射（与 `dream_pretrain` 系列一致），属训练阶段。

---

## 5. 与 EgoDex / EgoVerse 的差异

| | EgoDex | EgoVerse | WorldEngine |
|---|---|---|---|
| 原始视频 | 现成 mp4 | zarr JPEG | **mcap 内逐帧 av1 → 导出 h264 mp4** |
| latent 提取 | mp4 | zarr reencode | **mp4（导出后与 EgoDex 等价）** |
| 复用程度 | 基准 | 高 | **最高（导出 mp4 后 100% 复用 EgoDex 路径）** |

唯一 WorldEngine 专属步骤是 **Step 1 索引 + Step 2 视频导出**；其余（LAM 提取、convert、GEAR）
全部复用现成脚本。

---

## 6. 待迭代清单

1. **视频源**：用 `down/lview`（1280×720，已与 Hand Pipeline 统一）。LAM 通常按其训练分辨率
   resize，若需要可在 export 时缩放（`ffmpeg -vf scale`）以减小体积/对齐 LAM 输入。
2. **task 文本**：已从 `/session.task_description` 取每集自然语言任务（与 Hand Pipeline 同一份
   index），`language_code`/`task_id` 一并入索引；缺失才回退 `--task_text_fallback`。
3. **全量规模**：export（h264 重编码 1080p）是 CPU 瓶颈，LAM 提取是 GPU 瓶颈，分别用
   `--num_workers` 和多 GPU / 多节点分片。
4. **latent vs hand 一致性**：两条流程共用同一份 mp4 与索引，`episode_uid` 一致，可直接对照。
