# EgoDex + DreamDojo LAM Latent 提取流程（5Hz 预训练版）

本文档使用 **5Hz 采样 + stride=6 LAM 提取**，适用于预训练阶段。
后训练在机器人数据上可切换到 30Hz stride=1。

> 与 30Hz 版的区别：帧对为 `(frame_t, frame_{t+6})`，每对编码 200ms 的动作。
> 提取速度快 6 倍，训练 fps=5。

---

## 1. 你将得到什么

- EgoDex 结构索引：`data/egodex/index/egodex_index.jsonl`
- 5Hz 帧清单（**已有，可直接用**）：`data/egodex/manifests/egodex_5hz_frames.parquet`
- DreamDojo LAM latent（stride=6）：`data/egodex/manifests/dreamdojo_latent_actions_5hz.parquet`
- 5Hz LeRobot 训练集：`data/egodex_latent_pretrain_5hz_lerobot/`

---

## 2. 数据与模型准备

- EgoDex 数据：同 30Hz 版
- LAM 代码：`external/lam_project/`（不再依赖 `DreamDojo/external/lam/`）
- LAM checkpoint：`DreamDojo/checkpoints/LAM_400k.ckpt`（Lightning 格式，超参自动从 checkpoint 读取）

---

## 3. 端到端步骤

### Step 1: 扫描 EgoDex 结构并生成索引（如果已有可跳过）

```bash
python scripts/data/index_egodex_dataset.py \
  --egodex_root /data/egodex_raw \
  --output_json data/egodex/index/egodex_index.json \
  --output_jsonl data/egodex/index/egodex_index.jsonl
```

### Step 2: 生成 5Hz 帧清单（如果已有可跳过）

已有文件：`data/egodex/manifests/egodex_5hz_frames.parquet`（15,049,058 行，stride=6）。
如果没有，运行：

```bash
python scripts/data/build_egodex_5hz_manifest.py \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --source_fps 30 \
  --target_fps 5 \
  --output_parquet data/egodex/manifests/egodex_5hz_frames.parquet \
  --output_jsonl data/egodex/manifests/egodex_5hz_frames.jsonl \
  --output_episode_json data/egodex/manifests/egodex_episodes_5hz.json
```

### Step 3: 用 LAM 提取 5Hz latent action（stride=6）

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/run_multi_gpu_lam_extraction.sh \
  --index_jsonl data/egodex/index/egodex_index.jsonl \
  --frame_source mp4 \
  --stride 6
```

或直接用已有的 5Hz manifest：

```bash
bash scripts/data/run_multi_gpu_lam_extraction.sh \
  --manifest data/egodex/manifests/egodex_5hz_frames.parquet \
  --frame_source mp4
```

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/submit_lam_extraction.sh
```

<!-- Historical resource-allocation detail omitted. -->
- `--autoresume_uninstrumented`：每 4 小时自动续跑，`--resume` 跳过已完成 episode
- 日志：`data/egodex/manifests/lam_shards/shard_*.log`
- 监控进度：`grep '\[progress\]' data/egodex/manifests/lam_shards/shard_*.log | tail -20`
- 全部完成后手动 merge：

```bash
python -c "
import pyarrow.parquet as pq, pyarrow as pa
from pathlib import Path
files = sorted(Path('data/egodex/manifests/lam_shards').glob('shard_*.parquet'))
tables = [pq.read_table(f) for f in files if f.stat().st_size > 0]
pq.write_table(pa.concat_tables(tables), 'data/egodex/manifests/dreamdojo_latent_actions.parquet')
print('Merged', sum(len(t) for t in tables), 'rows')
"
```

说明：

- 使用 `external/lam_project/` 的 LAM 代码（不依赖 DreamDojo 文件夹）
- 只调用 `encode()`，不 decode，节省 ~40% 计算
- 超参从 checkpoint 自动读取，不再硬编码
- 默认过滤 <50 帧的 episode（`--min_frames 50`）
- stride=6：每个帧对为 `(frame_t, frame_{t+6})`，编码 200ms 时间跨度的动作
- 帧对数量只有 30Hz 的 1/6，提取速度快 ~6 倍
- 输出：`data/egodex/manifests/dreamdojo_latent_actions.parquet`

### Step 4: 5Hz manifest + latent 转 LeRobot

```bash
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --manifest data/egodex/manifests/egodex_5hz_frames.parquet \
  --latent_file data/egodex/manifests/dreamdojo_latent_actions.parquet \
  --frame_source mp4 \
  --video_mode reencode \
  --num_workers 16 \
  --output_root data/egodex_latent_pretrain_5hz_lerobot \
  --video_key front \
  --fps 5 \
  --state_dim 1 \
  --chunk_size 1000 \
  --overwrite
```

说明：

- `--fps 5`：输出视频和 timestamp 按 5Hz
- `--video_mode reencode`：5Hz 选取了子集帧，需要重编码（不能 symlink 原始 30Hz MP4）
- `--num_workers 16`：多进程并行编码加速

### Step 5: 生成 GEAR 元数据

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/egodex_latent_pretrain_5hz_lerobot \
  --embodiment-tag dream \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"latent":[0,32]}' \
  --task-key annotation.task \
  --force
```

### Step 6: 启动 pretrain

```bash
PRETRAIN_DATA_ROOT=./data/egodex_latent_pretrain_5hz_lerobot \
SMOKE_TEST=1 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain.sh
```

注意：训练 config 需要适配 5Hz：

- `latent_pretrain_relative.yaml` 中 `fps.dream` 改为 `5`
- video delta_indices 和 action delta_indices 的步数可能需要相应调整
  （5Hz 下 24 个 action step = 4.8s，30Hz 下 24 step = 0.8s）

---

## 4. 与 30Hz 版的对比

<!-- Historical resource-allocation table omitted. -->

---

## 5. 后续切换到 30Hz

预训练完成后，在机器人数据上后训练时：

1. 机器人数据用 30Hz stride=1 提取 latent
2. Fine-tune action head 以适应 stride=1 的 latent 分布
3. 视觉编码器和语言理解保留预训练权重
