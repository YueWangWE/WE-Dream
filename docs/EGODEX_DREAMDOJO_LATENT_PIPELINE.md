# EgoDex 30Hz 直连 + DreamDojo 官方 LAM Latent 提取流程

本文档用于把 `ml-egodex` 数据处理成可用于后续预训练的数据清单，并用 **DreamDojo 官方 LAM 权重**提取 `latent_action` 标签。

> 目标：不重新训练 LAM，只下载官方 checkpoint 并做离线提取。

---

## 1. 你将得到什么

- EgoDex 结构索引：`data/egodex/index/egodex_index.jsonl`
- 30Hz 帧清单（**30Hz 直连时可跳过**，下游脚本可直接读索引）：
  - `data/egodex/manifests/egodex_30hz_frames.parquet`
- DreamDojo LAM latent：
  - `data/egodex/manifests/dreamdojo_latent_actions.parquet`
- 30Hz 直连转换后的 LeRobot 训练集：
  - `data/egodex_latent_pretrain_lerobot/`

---

## 2. 数据与模型准备

### 2.1 EgoDex 数据（官方）

参考 `ml-egodex/README.md` 的下载链接。下载后解压，保留官方结构：`<split_or_part>/<task>/<id>.hdf5 + <id>.mp4` 配对。

### 2.2 LAM 权重与代码

- LAM 代码：`external/lam_project/`（不依赖 `DreamDojo/external/lam/`）
- LAM checkpoint：`DreamDojo/checkpoints/LAM_400k.ckpt`（Lightning 格式，超参自动从 checkpoint 读取）
- 下载：[https://huggingface.co/nvidia/DreamDojo](https://huggingface.co/nvidia/DreamDojo)

---

## 3. 脚本总览

- `scripts/data/index_egodex_dataset.py` — 扫描 EgoDex 结构
- `scripts/data/extract_dreamdojo_latent_actions.py` — LAM 提取 latent action（支持多 GPU/多节点分片、resume）
- `scripts/data/submit_lam_extraction.sh` — 多节点集群提交脚本
<!-- Historical resource-allocation detail omitted. -->
- `scripts/data/convert_30hz_manifest_to_lerobot.py` — 转 LeRobot 训练集（默认 symlink，极速）
- `scripts/train/pretrain.sh`（预训练入口）

> **最短路径（30Hz 直连）**：Step 1 → Step 2 → Step 3 → Step 4 → Step 5

---

## 4. 端到端步骤

### Step 1: 扫描 EgoDex 结构并生成索引（如果已有可跳过）

```bash
python scripts/data/index_egodex_dataset.py \
  --egodex_root /data/egodex_raw \
  --output_json data/egodex/index/egodex_index.json \
  --output_jsonl data/egodex/index/egodex_index.jsonl
```

### Step 2: 用 LAM 提取 30Hz latent action

使用 `external/lam_project/` 的 LAM 代码，只调用 `encode()`（不 decode），超参从 checkpoint 自动读取。

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/run_multi_gpu_lam_extraction.sh \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --frame_source mp4
```

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/submit_lam_extraction_30hz.sh
```

- `--autoresume_uninstrumented`：每 4 小时自动续跑，`--resume` 跳过已完成 episode
- 每个 episode 完成后立刻落盘，被 kill 最多丢 1 个 episode
- 日志：`data/egodex/manifests/lam_shards/shard_*.log`
- 监控进度：

```bash
tail -3 data/egodex/manifests/lam_shards/shard_*.log
```

全部完成后手动 merge：

```bash
# python -c "
# import pyarrow.parquet as pq, pyarrow as pa
# from pathlib import Path
# files = sorted(Path('data/egodex/manifests/lam_shards_30hz').glob('shard_*.parquet'))
# tables = [pq.read_table(f) for f in files if f.stat().st_size > 0]
# pq.write_table(pa.concat_tables(tables), 'data/egodex/manifests/dreamdojo_latent_actions.parquet')
# print('Merged', sum(len(t) for t in tables), 'rows')
# "

python - <<'EOF'
import pyarrow.parquet as pq
from pathlib import Path

files = sorted(Path('data/egodex/manifests/lam_shards_30hz').glob('shard_*.parquet'))
files = [f for f in files if f.stat().st_size > 0]
out = 'data/egodex/manifests/dreamdojo_latent_actions.parquet'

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

### Step 3: 转 LeRobot（使用 symlink，极速）

```bash
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --latent_file data/egodex/manifests/lam_shards_30hz \
  --frame_source mp4 \
  --video_mode symlink \
  --output_root data/egodex_latent_pretrain_lerobot \
  --video_key front \
  --fps 30 \
  --state_dim 1 \
  --chunk_size 1000 \
  --overwrite \
  --manifest_episode_batch 5000
```

说明：

- `--video_mode symlink`（默认）：创建软链接指向原始 MP4，**不重新编码视频**，速度提升 10-100x。
- `--index_jsonl`：直接读索引，跳过 manifest 生成步骤。
- 自动过滤 <50 帧的 episode（与 Step 2 对齐）。

### Step 4: 生成 GEAR 元数据

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/egodex_latent_pretrain_lerobot \
  --embodiment-tag dream_pretrain \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"latent":[0,32]}' \
  --task-key annotation.task \
  --force true
```

### Step 5: 启动 pretrain

```bash
PRETRAIN_DATA_ROOT=./data/egodex_latent_pretrain_lerobot \
SMOKE_TEST=1 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain.sh
```

```bash
PRETRAIN_DATA_ROOT=./data/egodex_latent_pretrain_lerobot \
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
t = pq.read_table('data/egodex/manifests/dreamdojo_latent_actions.parquet')
print(f'rows: {len(t)}, columns: {t.column_names}')
print(f'episodes: {len(set(t.column(\"episode_uid\").to_pylist()))}')
"
```

---

## 6. 常见问题

### Q1: 为什么有 missing 行？

- 多数来自 episode 尾部（`boundary_mode=drop`），约 2% 正常。

### Q2: 这个流程需要训练 LAM 吗？

- 不需要。直接使用官方下载的 `.ckpt` 做提取。

### Q3: symlink 模式训练时能正常加载视频吗？

- 能。训练 loader（decord/ffmpeg）透明读取 symlink，timestamp 对齐正确。
