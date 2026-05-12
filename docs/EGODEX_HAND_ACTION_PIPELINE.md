# EgoDex 真实手部动作（48-D Hand Pose）提取与训练流程

本文档用于把 EgoDex 数据集的 **真实手部姿态标注** 提取为 48-D 动作向量，替代之前的 32-D LAM latent action，并转换为可训练的 LeRobot 数据集。

> 与 Latent Pipeline 的区别：不再需要 LAM 模型，直接从 HDF5 标注中提取手部姿态。

---

## 1. 你将得到什么

- EgoDex 结构索引：`data/egodex/index/egodex_index.jsonl`（与 latent pipeline 共用）
- 48-D 手部动作 parquet：`data/egodex/manifests/hand_action_shards/`
- 转换后的 LeRobot 训练集：`data/egodex_hand_pretrain_lerobot/`

---

## 2. 动作表示（48-D Hand Pose）

### 2.1 格式定义

每帧一个 48-D 向量，表示双手在 **相机坐标系** 下的姿态：

| 偏移 | 维度 | 内容 | 来源 |
|------|------|------|------|
| 0–2 | 3 | 左手腕 3D 位置 | `transforms/leftHand[:3, 3]` |
| 3–8 | 6 | 左手腕 6D 连续旋转 | `transforms/leftHand[:3, :3]` → rot6d |
| 9–11 | 3 | 左拇指指尖 3D | `transforms/leftThumbTip[:3, 3]` |
| 12–14 | 3 | 左食指指尖 3D | `transforms/leftIndexFingerTip[:3, 3]` |
| 15–17 | 3 | 左中指指尖 3D | `transforms/leftMiddleFingerTip[:3, 3]` |
| 18–20 | 3 | 左无名指指尖 3D | `transforms/leftRingFingerTip[:3, 3]` |
| 21–23 | 3 | 左小指指尖 3D | `transforms/leftLittleFingerTip[:3, 3]` |
| 24–26 | 3 | 右手腕 3D 位置 | `transforms/rightHand[:3, 3]` |
| 27–32 | 6 | 右手腕 6D 连续旋转 | `transforms/rightHand[:3, :3]` → rot6d |
| 33–35 | 3 | 右拇指指尖 3D | `transforms/rightThumbTip[:3, 3]` |
| 36–38 | 3 | 右食指指尖 3D | `transforms/rightIndexFingerTip[:3, 3]` |
| 39–41 | 3 | 右中指指尖 3D | `transforms/rightMiddleFingerTip[:3, 3]` |
| 42–44 | 3 | 右无名指指尖 3D | `transforms/rightRingFingerTip[:3, 3]` |
| 45–47 | 3 | 右小指指尖 3D | `transforms/rightLittleFingerTip[:3, 3]` |

### 2.2 坐标系转换

EgoDex HDF5 中的 `transforms/camera` 是 ARKit 的 camera-to-world 变换矩阵。提取时：
1. 求逆得到 world-to-camera 变换 T_w2c
2. 所有关节位置：p_cam = R_w2c @ p_world + t_w2c
3. 所有旋转矩阵：R_cam = R_w2c @ R_world

### 2.3 6-D 连续旋转表示

采用 Zhou et al. (CVPR 2019) 的方法，取旋转矩阵的前两列作为 6 维连续表示，避免了四元数/欧拉角的不连续性问题。

---

## 3. 脚本总览

- `scripts/data/index_egodex_dataset.py` — 扫描 EgoDex 结构（**共用，无需重跑**）
- `scripts/data/extract_egodex_hand_actions.py` — 提取 48-D 手部动作（支持多节点分片、resume）
- `scripts/data/convert_30hz_manifest_to_lerobot.py` — 转 LeRobot 训练集（**共用**）
- `scripts/data/convert_lerobot_to_gear.py` — 生成 GEAR 元数据（**共用**）
- `scripts/train/pretrain_hand.sh` — 预训练入口

> **最短路径**：Step 1 → Step 2 → Step 3 → Step 4 → Step 5

---

## 4. 端到端步骤

### Step 1: 扫描 EgoDex 结构并生成索引（已有可跳过）

```bash
# 默认自动使用所有 CPU 核并行（--num_workers 0），速度提升数倍
python scripts/data/index_egodex_dataset.py \
  --egodex_root /data/boqianli/liboqian_data/Egodex_original \
  --output_json data/egodex/index/egodex_index.json \
  --output_jsonl data/egodex/index/egodex_index.jsonl

# 可选：手动指定并行进程数（例如 16 进程）
python scripts/data/index_egodex_dataset.py \
  --egodex_root /data/boqianli/liboqian_data/Egodex_original \
  --output_json data/egodex/index/egodex_index.json \
  --output_jsonl data/egodex/index/egodex_index.jsonl \
  --num_workers 16

# 串行模式（调试用）
python scripts/data/index_egodex_dataset.py \
  --egodex_root /data/boqianli/liboqian_data/Egodex_original \
  --output_json data/egodex/index/egodex_index.json \
  --output_jsonl data/egodex/index/egodex_index.jsonl \
  --num_workers 1
```

### Step 2: 提取 48-D 手部动作

**不需要 GPU，不需要 LAM 模型**——纯粹从 HDF5 标注中读取并做坐标变换。

**单进程（调试）**：

```bash
python scripts/data/extract_egodex_hand_actions.py \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --output_dir data/egodex/manifests/hand_action_shards \
  --min_frames 50
```

<!-- Historical resource-allocation detail omitted. -->

纯 CPU 操作，瓶颈在磁盘 IO 和单核计算。通过分片并行可线性加速。
将所有 episode 按 hash 分成 N 份，开 N 个进程各跑一份：

```bash
# 开 8 个并行进程（根据 CPU 核数和磁盘 IO 调整 NUM_SHARDS）
NUM_SHARDS=8
for k in $(seq 0 $((NUM_SHARDS-1))); do
  python scripts/data/extract_egodex_hand_actions.py \
    --index_jsonl data/egodex/index/egodex_index.jsonl \
    --output_dir data/egodex/manifests/hand_action_shards \
    --min_frames 50 \
    --shard_idx $k \
    --num_shards $NUM_SHARDS \
    --resume &
done
wait
echo "All shards done."
```

说明：
- 每个进程产出一个文件：`shard_0000.parquet` ~ `shard_0007.parquet`
- `--resume`：被 kill 或中断后重跑，自动跳过已完成的 episode
- `NUM_SHARDS` 建议设为 4~16，取决于 CPU 核数和磁盘带宽

**多节点集群并行**（如有 SLURM）：

```bash
# 节点 k（k = 0..15）上运行：
python scripts/data/extract_egodex_hand_actions.py \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --output_dir data/egodex/manifests/hand_action_shards \
  --min_frames 50 \
  --shard_idx $k \
  --num_shards 16 \
  --resume
```

**流式 merge（可选）**：

下游 `convert_30hz_manifest_to_lerobot.py` 可直接读取 shard 目录，无需手动 merge。
如果需要单文件做校验，可以用以下流式合并（逐 shard 读写，内存占用 = 单个 shard 大小）：

```bash
python - <<'EOF'
import pyarrow.parquet as pq
from pathlib import Path

files = sorted(Path('data/egodex/manifests/hand_action_shards').glob('shard_*.parquet'))
files = [f for f in files if f.stat().st_size > 0]
out = 'data/egodex/manifests/hand_actions.parquet'

writer = None
total = 0
for i, f in enumerate(files):
    t = pq.read_table(f)
    if writer is None:
        writer = pq.ParquetWriter(out, t.schema)
    writer.write_table(t)
    total += len(t)
    del t
    print(f'[{i+1}/{len(files)}] {f.name}  cumulative={total:,}', flush=True)

if writer:
    writer.close()
print(f'Done. Total rows: {total:,}')
EOF
```

### Step 3: 转 LeRobot

```bash
# 默认 symlink 模式（极速，不占额外空间，本机训练推荐）
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --latent_file data/egodex/manifests/hand_action_shards \
  --frame_source mp4 \
  --video_mode symlink \
  --output_root data/egodex_hand_pretrain_lerobot \
  --video_key front \
  --fps 30 \
  --state_dim 1 \
  --chunk_size 1000 \
  --overwrite \
  --manifest_episode_batch 50000 \
  --num_workers 32

# copy 模式（完整拷贝视频，可移植/备份推荐）
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --latent_file data/egodex/manifests/hand_action_shards \
  --frame_source mp4 \
  --video_mode copy \
  --output_root data/egodex_hand_pretrain_lerobot \
  --video_key front \
  --fps 30 \
  --state_dim 1 \
  --chunk_size 1000 \
  --overwrite \
  --manifest_episode_batch 50000 \
  --num_workers 16
```

#### 并行加速

脚本内置两层并行机制：

**方式 A：进程内多 worker（推荐）**

通过 `--num_workers N` 在每个 batch 内启动 N 个子进程并行处理 episode：

| 参数 | 说明 |
|------|------|
| `--num_workers 0` | 串行（默认） |
| `--num_workers 32` | 32 路并行，symlink 模式推荐 |
| `--manifest_episode_batch 50000` | 设大以让每批有足够 episode 喂给 worker pool |

**方式 B：多进程分片**

启动多个独立进程，各自只处理自己负责的 episode 子集（按 `episode_idx % num_shards == shard_idx` 分配）：

```bash
# 4 个进程分片并行，每个再内部开 8 worker
for i in $(seq 0 3); do
  python scripts/data/convert_30hz_manifest_to_lerobot.py \
    --index_jsonl data/egodex/index/egodex_index.jsonl \
    --latent_file data/egodex/manifests/hand_action_shards \
    --frame_source mp4 \
    --video_mode symlink \
    --output_root data/egodex_hand_pretrain_lerobot \
    --video_key front \
    --fps 30 \
    --state_dim 1 \
    --chunk_size 1000 \
    --manifest_episode_batch 50000 \
    --num_workers 8 \
    --shard_idx $i \
    --num_shards 4 \
    --resume &
done
wait
```

> **注意**：多 shard 模式下必须使用 `--resume`，不能用 `--overwrite`（否则后启动的进程会删除先启动进程的输出）。
> 只有 `--shard_idx 0` 会写 `meta/info.json`，其余 shard 仅写 data + video 文件。

说明：
- `--latent_file` 指向 shard 目录（脚本自动识别 `hand_action` 列名）
- `--video_mode` 三种选择：
  - `symlink`：创建软链接指向原始 mp4（极速，零空间占用，但不可移植）
  - `copy`：直接拷贝原始 mp4（较快，无质量损失，可移植/备份用）
  - `reencode`：解码后重新编码（慢，用于 EgoVerse zarr 等无现成 mp4 的场景）
- 自动过滤 <50 帧的 episode

### Step 4: 生成 GEAR 元数据

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/egodex_hand_pretrain_lerobot \
  --embodiment-tag hand_pretrain_egodex \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"hand_pose":[0,48]}' \
  --task-key annotation.task \
  --force true
```

注意：
- `--embodiment-tag` 改为 `hand_pretrain_egodex`（不再是 `dream_pretrain_egodex`）
- `--action-keys` 改为 `hand_pose [0,48]`（不再是 `latent [0,32]`）

### Step 5: 启动 pretrain

```bash
HAND_PRETRAIN_DATA_EGODEX=./data/egodex_hand_pretrain_lerobot \
SMOKE_TEST=1 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain_hand.sh
```

```bash
HAND_PRETRAIN_DATA_EGODEX=./data/egodex_hand_pretrain_lerobot \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain_hand.sh
```

---

## 5. 快速校验

### 5.1 数值检查

```bash
python -c "
import pyarrow.parquet as pq
t = pq.read_table('data/egodex/manifests/hand_actions.parquet')
print(f'rows: {len(t)}, columns: {t.column_names}')
print(f'episodes: {len(set(t.column(\"episode_uid\").to_pylist()))}')
import numpy as np
actions = np.array(t.column('hand_action').to_pylist()[:10])
print(f'action shape: {actions.shape}')
print(f'action range: [{actions.min():.4f}, {actions.max():.4f}]')
print(f'action mean: {actions.mean():.4f}')
"
```

### 5.2 可视化验证（投影手部关键点到视频）

将 48-D 手部动作（相机坐标系 3D 位置）通过 EgoDex 相机内参投影到视频帧上，直观验证数据对齐。

```bash
# 随机采样 5 个 episode，每个最多渲染 200 帧
python scripts/data/visualize_hand_actions_on_video.py \
  --dataset_root data/egodex_hand_pretrain_lerobot \
  --output_dir data/egodex_hand_viz \
  --num_episodes 5 \
  --max_frames 200 \
  --seed 42

# 指定特定 episode
python scripts/data/visualize_hand_actions_on_video.py \
  --dataset_root data/egodex_hand_pretrain_lerobot \
  --output_dir data/egodex_hand_viz \
  --episode_ids 0 100 500 1000 5000
```

输出为带标注的 MP4 视频，每帧绘制：

- 绿色圆点 = 左手腕，蓝色圆点 = 右手腕
- 彩色小圆点 = 各指尖（紫色=拇指，红色=食指，白色=中指，黄绿=无名指，青色=小指）
- 手腕到各指尖的连线

投影点准确覆盖视频中手的位置即表示坐标变换和数据提取正确。

### 5.3 对比验证（原始 HDF5 vs 处理后 LeRobot）

将原始 EgoDex HDF5 标注和处理后的 LeRobot 48-D action 向量分别投影到同一视频帧上，左右拼接输出，直观对比数据处理管线是否正确。

```bash
# 随机采样 50 个 episode
python scripts/data/compare_hand_viz_original_vs_lerobot.py \
  --dataset_root data/egodex_hand_pretrain_lerobot \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --output_dir data/egodex_compare_viz \
  --num_episodes 50 \
  --max_frames 200 \
  --seed 42

# 指定特定 episode
python scripts/data/compare_hand_viz_original_vs_lerobot.py \
  --dataset_root data/egodex_hand_pretrain_lerobot \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --output_dir data/egodex_compare_viz \
  --episode_ids 0 100 500 1000 5000
```

输出为左右拼接的 MP4 视频（3840x1080）：

- **左半边**（"Original HDF5"）：直接从原始 HDF5 的 `transforms/` 读取手部关节，实时做 world→camera 变换后投影
- **右半边**（"Processed LeRobot"）：从处理后的 parquet 读取 48-D action 向量投影

两边关键点位置完全重合即表示整个数据处理管线正确。

---

## 6. 上传数据集到 HuggingFace

数据集包含 ~326 个 chunk（每个 chunk 约 1000 个 parquet + 1000 个视频），直接一次性上传会因文件数过多触发 HuggingFace 的 500 错误或 API 速率限制。因此使用分 chunk 上传脚本 `scripts/data/upload_egodex_chunked.sh`，按 chunk 逐批调用 `huggingface-cli upload`。

### 基本用法

```bash
# 串行上传（最安全）
bash scripts/data/upload_egodex_chunked.sh

# 3 个 chunk 并行上传（加快速度）
bash scripts/data/upload_egodex_chunked.sh --parallel 3

# 断点续传：从第 100 个 chunk 继续
bash scripts/data/upload_egodex_chunked.sh --parallel 2 --start-chunk 100

# 预览模式（只打印命令，不实际上传）
bash scripts/data/upload_egodex_chunked.sh --parallel 3 --dry-run
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--parallel N` | 1 | 并行上传的 chunk 数量（建议 ≤3，避免触发速率限制） |
| `--start-chunk N` | 0 | 从第 N 个 chunk 开始（用于断点续传） |
| `--data-dir PATH` | `/data/boqianli/liboqian_data/WAM_processed_data/Egodex_hand_pretrain_lerobot` | 本地数据集路径 |
| `--repo REPO` | `Boqian-Li/WAM_Psi_Egodex_dataset` | HuggingFace 仓库名 |
| `--remote-prefix PREFIX` | `basename(--data-dir)` | 远端目录前缀，默认自动取 `--data-dir` 的最后一级目录名 |
| `--dry-run` | - | 只打印命令不执行 |

> 建议在 tmux 中运行。脚本会自动处理 videos 目录下的软链接（`huggingface-cli upload` 会解引用 symlink 上传实际文件）。

### 错误处理与重试机制

脚本内置自动重试：每个 chunk 的 data/videos 上传失败后，会以递增间隔（60s, 120s, 180s...）自动重试，最多 5 次。若 5 次均失败则终止脚本，日志会显示失败的 chunk 编号和阶段（data/videos），用 `--start-chunk` 从该 chunk 继续即可。

`huggingface-cli upload` 是幂等的（基于文件 hash 比对），重传不会导致文件重复或损坏。常见的 504 Gateway Timeout 通常只是响应超时，服务端的 commit 实际已成功，重试时会显示 `No files have been modified since last commit`。

### 压缩提交历史（Squash）

随着上传 chunk 增多，仓库的 commit 数会线性增长（每个 chunk 的 data 和 videos 各产生一次 commit）。commit 过多会导致服务端处理变慢，504 超时越来越频繁。

当 504 开始频繁出现时，可以在暂停上传后压缩历史：

```python
from huggingface_hub import HfApi
api = HfApi()
api.super_squash_history(repo_id="Boqian-Li/WAM_Psi_Egodex_dataset", repo_type="dataset")
```

此操作将所有 commit 合并为一个，只压缩 git 历史，不修改任何文件。建议操作前后各运行一次验证脚本确认文件完整：

```python
from huggingface_hub import HfApi
api = HfApi()
repo_id = "Boqian-Li/WAM_Psi_Egodex_dataset"
prefix = "Egodex_hand_pretrain_lerobot"

data = set(f.path.split("/")[-1] for f in api.list_repo_tree(repo_id, path_in_repo=f"{prefix}/data", repo_type="dataset", recursive=False) if f.path.split("/")[-1].startswith("chunk-"))
videos = set(f.path.split("/")[-1] for f in api.list_repo_tree(repo_id, path_in_repo=f"{prefix}/videos", repo_type="dataset", recursive=False) if f.path.split("/")[-1].startswith("chunk-"))

print(f"data chunks: {len(data)}, video chunks: {len(videos)}")
print(f"只有 data 没有 videos: {sorted(data - videos) or '无'}")
print(f"只有 videos 没有 data: {sorted(videos - data) or '无'}")
both = sorted(int(c.split('-')[1]) for c in data & videos)
print(f"完整范围: chunk-{both[0]:03d} ~ chunk-{both[-1]:03d}")
```

### 上传可视化视频

```bash
huggingface-cli upload \
  Boqian-Li/WAM_Psi_Egodex_dataset \
  /data/boqianli/liboqian_data/WAM_processed_data/viz_hand_on_video_egodex \
  viz_hand_on_video_egodex \
  --repo-type=dataset
```

---

## 7. 与 Latent Pipeline 的对比

<!-- Historical resource-allocation table omitted. -->

---

## 8. 常见问题

### Q1: 提取的动作单位是什么？
位置单位为米（meters），旋转为无量纲的 6-D 连续表示。

### Q2: 为什么用相机坐标系？
相机坐标系使得手的位置相对于视角固定，与模型看到的视频帧对齐。EgoDex 原始标注在 ARKit 世界坐标系中，必须转到相机坐标系才有意义。

### Q3: 能否只提取单手？
可以。修改提取脚本只输出 24-D（一只手），但训练配置也需要相应调整 `max_action_dim`。

### Q4: 置信度低的帧怎么处理？
目前不做过滤，所有帧都输出。如需过滤，可在提取脚本中添加 `--min_confidence` 参数，根据 HDF5 中的 `confidences/` 组进行过滤。

---

## 9. 从 HuggingFace 下载数据集

数据集位于 `Boqian-Li/WAM_Psi_Egodex_dataset`，目标文件夹为 `Egodex_hand_pretrain_lerobot/`。

### 方式一：下载脚本（推荐）

使用 `scripts/data/download_hf_dataset.sh`，内置自动重试和 429 降级检测（`huggingface_hub` 遇到 429 但 `local_dir` 已存在时会静默返回 exit code 0，脚本会检测此情况并继续重试）。

```bash
# 前置：登录 + 安装依赖
huggingface-cli login
pip install huggingface_hub[hf_xet]

# 下载（建议在 tmux 中运行）
bash scripts/data/download_hf_dataset.sh \
    Boqian-Li/WAM_Psi_Egodex_dataset \
    "Egodex_hand_pretrain_lerobot/**" \
    /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/

# 重命名（如果本地目录名需要大写 D）
mv /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/Egodex_hand_pretrain_lerobot \
   /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/EgoDex_hand_pretrain_lerobot
```

脚本参数：`<REPO> <INCLUDE_PATTERN> <LOCAL_DIR> [MAX_RETRIES=100] [WAIT_SECONDS=180]`

### 方式二：git sparse clone + git-xet（大量小文件最快）

适合本数据集（~326 chunk × 2000 文件 ≈ 65 万小文件），Xet 协议可批量传输。

```bash
# 0. 安装 git-xet 和 git-lfs（无需 sudo，安装到 ~/.local/bin）
curl --proto '=https' --tlsv1.2 -sSf \
  https://raw.githubusercontent.com/huggingface/xet-core/refs/heads/main/git_xet/install.sh | sh
# 如果脚本因缺少 sudo 失败，手动安装：
#   mkdir -p ~/.local/bin
#   curl -sSL -o /tmp/git-xet.zip https://github.com/huggingface/xet-core/releases/download/git-xet-v0.2.1/git-xet-linux-x86_64.zip
#   unzip /tmp/git-xet.zip -d /tmp && cp /tmp/git-xet ~/.local/bin/ && chmod +x ~/.local/bin/git-xet
export PATH="$HOME/.local/bin:$PATH"
git xet install
git lfs install

# 1. Sparse clone（只拉元数据，不下载文件内容）
git clone --depth 1 --filter=blob:none --sparse \
  <processed-dataset-url> \
  /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/_hf_clone

cd /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/_hf_clone

# 2. 设置 sparse-checkout 只拉目标文件夹
git sparse-checkout set Egodex_hand_pretrain_lerobot

# 3. 拉取 LFS/Xet 文件内容
git lfs pull --include="Egodex_hand_pretrain_lerobot/**"

# 4. 移动到目标位置
mv Egodex_hand_pretrain_lerobot/* \
   /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/EgoDex_hand_pretrain_lerobot/

# 5. 清理
cd .. && rm -rf _hf_clone
```
