# EgoVerse 30Hz 直连 + DreamDojo 官方 LAM Latent 提取流程

本文档用于把本地 `EgoVerse` zarr 数据整理成可训练清单，并用 **DreamDojo 官方 LAM 权重**提取 `latent_action` 标签。

> 目标：不训练 LAM，仅下载官方 checkpoint 做离线提取。

---

## 1. 你将得到什么

- EgoVerse 结构索引：`data/egoverse/index/egoverse_index.jsonl`
- DreamDojo LAM latent：`data/egoverse/manifests/dreamdojo_latent_actions.parquet`
- 30Hz 直连转换后的 LeRobot 训练集：`data/egoverse_latent_pretrain_lerobot/`

---

## 2. 数据与模型准备

### 2.1 EgoVerse 本地 zarr 数据

```text
/lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/datasets/egoverse
```

目录下每个 episode 应至少包含：`<episode_uid>/zarr.json` + `<episode_uid>/images.front_1`

### 2.2 LAM 权重与代码

- LAM 代码：`external/lam_project/`（不依赖 `DreamDojo/external/lam/`）
- LAM checkpoint：`DreamDojo/checkpoints/LAM_400k.ckpt`（Lightning 格式，超参自动从 checkpoint 读取）
- 下载：[https://huggingface.co/nvidia/DreamDojo](https://huggingface.co/nvidia/DreamDojo)

---

## 3. 脚本总览

- `scripts/data/index_egoverse_zarr_dataset.py` — 扫描 EgoVerse zarr 结构
- `scripts/data/extract_dreamdojo_latent_actions.py` — LAM 提取 latent action（支持多 GPU/多节点分片、resume）
- `scripts/data/submit_lam_extraction.sh` — 多节点集群提交脚本（需改 EgoVerse 参数）
<!-- Historical resource-allocation detail omitted. -->
- `scripts/data/convert_30hz_manifest_to_lerobot.py` — 转 LeRobot 训练集（zarr 需重编码视频）
- `scripts/train/pretrain.sh`（预训练入口）

> **最短路径（30Hz 直连）**：Step 1 → Step 2 → Step 3 → Step 4 → Step 5

---

## 4. 端到端步骤

### Step 1: 扫描 EgoVerse zarr 并生成索引（如果已有可跳过）

```bash
python scripts/data/index_egoverse_zarr_dataset.py \
  --egoverse_root /lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/datasets/egoverse \
  --output_json data/egoverse/index/egoverse_index.json \
  --output_jsonl data/egoverse/index/egoverse_index.jsonl
```

### Step 2: 用 LAM 提取 30Hz latent action

使用 `external/lam_project/` 的 LAM 代码，只调用 `encode()`（不 decode），超参从 checkpoint 自动读取。

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/run_multi_gpu_lam_extraction.sh \
  --index_jsonl data/egoverse/index/egoverse_index.jsonl \
  --frame_source egoverse_zarr
```

**多节点集群提交（推荐）**：

```bash
bash scripts/data/submit_lam_extraction_30hz_egoverse.sh
```

全部完成后手动流式 merge（避免 OOM）：

```bash
python - <<'EOF'
import pyarrow.parquet as pq
from pathlib import Path

files = sorted(Path('data/egoverse/manifests/lam_shards_30hz_16').glob('shard_*.parquet'))
files = [f for f in files if f.stat().st_size > 0]
out = 'data/egoverse/manifests/dreamdojo_latent_actions.parquet'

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

说明：

- 使用 `external/lam_project/` 的 LAM 代码（不依赖 DreamDojo 文件夹）
- 只调用 `encode()`，不 decode，节省 ~40% 计算
- 超参从 checkpoint 自动读取，不再硬编码
- 默认过滤 <50 帧的 episode（`--min_frames 50`）
- `--resume` 支持被 kill 后续跑

### Step 3: 转 LeRobot

> **注意**：EgoVerse 使用 zarr 格式，不能用 symlink 模式（需要将 zarr JPEG 帧编码为 MP4）。

```bash
cd /lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/users/yuewang/workspace/project7
conda activate /lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/users/yuewang/workspace/envs/dreamzero
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl data/egoverse/index/egoverse_index.jsonl \
  --latent_file data/egoverse/manifests/lam_shards_30hz_16 \
  --frame_source egoverse_zarr \
  --video_mode reencode \
  --num_workers 12 \
  --output_root data/egoverse_latent_pretrain_lerobot \
  --video_key front \
  --fps 30 \
  --state_dim 1 \
  --chunk_size 1000 \
  --resume \
  --manifest_episode_batch 3000
```

说明：

- `--latent_file` 直接指向 shard 目录，每个 batch 只读相关 shard,避免扫全表。
- `--video_mode reencode`：zarr 帧必须重新编码为 MP4（无法 symlink）。
- `--num_workers 24`：多进程并行编码（节点 80 核可适当调高，但 IO 争抢会限制收益）。
- `--manifest_episode_batch 3000`：减少 latent shard 加载次数。
- 自动过滤 <50 帧的 episode（与 Step 2 对齐）。

**断点续传**：节点中断后，把 `--overwrite` 换成 `--resume` 重新提交。脚本会保留已生成的 parquet+video，自动跳过已完成的 episode。

```bash
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl data/egoverse/index/egoverse_index.jsonl \
  --latent_file data/egoverse/manifests/lam_shards_30hz_16 \
  --frame_source egoverse_zarr \
  --video_mode reencode \
  --num_workers 12 \
  --output_root data/egoverse_latent_pretrain_lerobot \
  --video_key front \
  --fps 30 \
  --state_dim 1 \
  --chunk_size 1000 \
  --resume \
  --manifest_episode_batch 3000
```

> **注意**：resume 依赖 `episode_idx` 和 `egoverse_index.jsonl` 行顺序对应。**不要重新生成 index JSONL** 或修改它的顺序，否则同一个 ep_uid 会被分配到不同的 episode_idx，resume 会错乱。改 `--manifest_episode_batch` 是安全的。

**多节点提交（推荐，~5x 加速）**：

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/submit_convert_egoverse_to_lerobot.sh
```

每个节点用 `--shard_idx=NODE_ID --num_shards=8` 处理 1/8 的 episode，共享 `output_root`，自带 `--resume`。脚本里可调：

<!-- Historical resource-allocation detail omitted. -->
- `NUM_WORKERS_PER_NODE`（默认 12）
- `MANIFEST_BATCH`（默认 3000）

监控：
```bash
tail -f data/egoverse_latent_pretrain_lerobot/convert_logs/node_0.log

find data/egoverse_latent_pretrain_lerobot -name "*.tmp" -delete

```

> 多节点 + resume 完全安全：`episode_idx` 全局递增，不同节点处理不同 idx，文件名不冲突。如果某个节点中断，重新提交会自动跳过已完成 episode。

### Step 4: 生成 GEAR 元数据

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/egoverse_latent_pretrain_lerobot \
  --embodiment-tag dream_pretrain \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"latent":[0,32]}' \
  --task-key annotation.task \
  --force true
```

### Step 5: 启动 pretrain

```bash
PRETRAIN_DATA_ROOT=./data/egoverse_latent_pretrain_lerobot \
SMOKE_TEST=1 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain.sh
```

```bash
PRETRAIN_DATA_ROOT=./data/egoverse_latent_pretrain_lerobot \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain.sh
```

---

## 5. 快速校验

- latent 提取行数是否合理（boundary drop 约 2%）
- `latent_dim` 是否稳定一致（32）

```bash
python -c "
import pyarrow.parquet as pq
t = pq.read_table('data/egoverse/manifests/dreamdojo_latent_actions.parquet')
print(f'rows: {len(t)}, columns: {t.column_names}')
print(f'episodes: {len(set(t.column(\"episode_uid\").to_pylist()))}')
"
```

---

## 6. 常见问题

### Q1: 报错提示没有 zarr 包？

- 需要在当前环境安装 `zarr`。

### Q2: 为什么有 missing 行？

- 多数来自 episode 尾部（`boundary_mode=drop`），约 2% 正常。

### Q3: 这个流程会改动原始 zarr 数据吗？

- 不会。全流程只读原始数据。

### Q4: symlink 模式能用吗？

- 不能。EgoVerse 是 zarr 格式（JPEG 帧序列），必须重编码为 MP4。
