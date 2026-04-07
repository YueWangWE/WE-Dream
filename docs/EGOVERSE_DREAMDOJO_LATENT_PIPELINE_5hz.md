# EgoVerse + DreamDojo LAM Latent 提取流程（5Hz 预训练版）

本文档使用 **5Hz 采样 + stride=6 LAM 提取**，适用于预训练阶段。
后训练在机器人数据上可切换到 30Hz stride=1。

> 与 30Hz 版的区别：帧对为 `(frame_t, frame_{t+6})`，每对编码 200ms 的动作。
> 提取速度快 6 倍，训练 fps=5。

---

## 1. 你将得到什么

- EgoVerse 结构索引：`data/egoverse/index/egoverse_index.jsonl`
- 5Hz 帧清单：`data/egoverse/manifests/egoverse_5hz_frames.parquet`
- DreamDojo LAM latent（stride=6）：`data/egoverse/manifests/dreamdojo_latent_actions.parquet`
- 5Hz LeRobot 训练集：`data/egoverse_latent_pretrain_5hz_lerobot/`

---

## 2. 数据与模型准备

- EgoVerse zarr 数据：`/lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/datasets/egoverse`
- LAM 代码：`external/lam_project/`（不再依赖 `DreamDojo/external/lam/`）
- LAM checkpoint：`DreamDojo/checkpoints/LAM_400k.ckpt`（Lightning 格式，超参自动从 checkpoint 读取）

---

## 3. 端到端步骤

### Step 1: 扫描 EgoVerse zarr 并生成索引（如果已有可跳过）

```bash
python scripts/data/index_egoverse_zarr_dataset.py \
  --egoverse_root /lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/datasets/egoverse \
  --output_json data/egoverse/index/egoverse_index.json \
  --output_jsonl data/egoverse/index/egoverse_index.jsonl
```

### Step 2: 生成 5Hz 帧清单（如果已有可跳过）

```bash
python scripts/data/build_egoverse_5hz_manifest.py \
  --index_jsonl data/egoverse/index/egoverse_index.jsonl \
  --source_fps 30 \
  --target_fps 5 \
  --output_parquet data/egoverse/manifests/egoverse_5hz_frames.parquet \
  --output_jsonl data/egoverse/manifests/egoverse_5hz_frames.jsonl \
  --output_episode_json data/egoverse/manifests/egoverse_episodes_5hz.json \
  --require_front_camera
```

### Step 3: 用 LAM 提取 5Hz latent action（stride=6）

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/run_multi_gpu_lam_extraction.sh \
  --index_jsonl data/egoverse/index/egoverse_index.jsonl \
  --frame_source egoverse_zarr \
  --stride 6
```

或直接用已有的 5Hz manifest：

```bash
bash scripts/data/run_multi_gpu_lam_extraction.sh \
  --manifest data/egoverse/manifests/egoverse_5hz_frames.parquet \
  --frame_source egoverse_zarr
```

<!-- Historical resource-allocation detail omitted. -->

修改 `scripts/data/submit_lam_extraction.sh` 中的参数：
- `MANIFEST` 改为 `data/egoverse/manifests/egoverse_5hz_frames.parquet`
- `FRAME_SOURCE` 改为 `egoverse_zarr`
- `JOB_NAME` 改为 `lam_extract_egoverse_5hz`

然后提交：

```bash
bash scripts/data/submit_lam_extraction.sh
```

<!-- Historical resource-allocation detail omitted. -->
- `--autoresume_uninstrumented`：每 4 小时自动续跑，`--resume` 跳过已完成 episode
- 日志：`data/egoverse/manifests/lam_shards/shard_*.log`
- 监控进度：`grep '\[progress\]' data/egoverse/manifests/lam_shards/shard_*.log | tail -20`
- 全部完成后手动 merge：

```bash
python -c "
import pyarrow.parquet as pq, pyarrow as pa
from pathlib import Path
files = sorted(Path('data/egoverse/manifests/lam_shards').glob('shard_*.parquet'))
tables = [pq.read_table(f) for f in files if f.stat().st_size > 0]
pq.write_table(pa.concat_tables(tables), 'data/egoverse/manifests/dreamdojo_latent_actions.parquet')
print('Merged', sum(len(t) for t in tables), 'rows')
"
```

说明：

- 使用 `external/lam_project/` 的 LAM 代码（不依赖 DreamDojo 文件夹）
- 只调用 `encode()`，不 decode，节省 ~40% 计算
- 超参从 checkpoint 自动读取，不再硬编码
- stride=6：每个帧对为 `(frame_t, frame_{t+6})`，编码 200ms 时间跨度的动作
- 帧对数量只有 30Hz 的 1/6，提取速度快 ~6 倍
- 输出：`data/egoverse/manifests/dreamdojo_latent_actions.parquet`

### Step 4: 5Hz manifest + latent 转 LeRobot

> **注意**：EgoVerse 使用 zarr 格式，不能用 symlink 模式（需要将 zarr JPEG 帧编码为 MP4）。

```bash
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --manifest data/egoverse/manifests/egoverse_5hz_frames.parquet \
  --latent_file data/egoverse/manifests/dreamdojo_latent_actions.parquet \
  --frame_source egoverse_zarr \
  --video_mode reencode \
  --num_workers 16 \
  --output_root data/egoverse_latent_pretrain_5hz_lerobot \
  --video_key front \
  --fps 5 \
  --state_dim 1 \
  --chunk_size 1000 \
  --overwrite
```

### Step 5: 生成 GEAR 元数据

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/egoverse_latent_pretrain_5hz_lerobot \
  --embodiment-tag dream \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"latent":[0,32]}' \
  --task-key annotation.task \
  --force
```

### Step 6: 启动 pretrain

```bash
PRETRAIN_DATA_ROOT=./data/egoverse_latent_pretrain_5hz_lerobot \
SMOKE_TEST=1 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain.sh
```

注意：训练 config 需要适配 5Hz：

- `latent_pretrain_relative.yaml` 中 `fps.dream` 改为 `5`
- video delta_indices 和 action delta_indices 的步数可能需要相应调整

---

## 4. 与 30Hz 版的对比

| | 30Hz (stride=1) | 5Hz (stride=6) |
|---|---|---|
| 帧对含义 | `LAM(frame_t, frame_{t+1})`，33ms 微动作 | `LAM(frame_t, frame_{t+6})`，200ms 粗动作 |
| 每 episode 帧对数 | ~263 | ~44 |
| 提取速度 | ~23s/episode | ~4s/episode |
| LeRobot 转换 | symlink（MP4）/ reencode（zarr） | reencode |
| 适用场景 | 精细控制（fine-tuning） | 预训练、粗动作学习 |

---

## 5. 后续切换到 30Hz

预训练完成后，在机器人数据上后训练时：

1. 机器人数据用 30Hz stride=1 提取 latent
2. Fine-tune action head 以适应 stride=1 的 latent 分布
3. 视觉编码器和语言理解保留预训练权重
