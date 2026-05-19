# EgoVerse 30Hz 直连 + DreamDojo 官方 LAM Latent 提取流程

本文档用于把本地 `EgoVerse` zarr 数据整理成可训练清单，并用 **DreamDojo 官方 LAM 权重**提取 `latent_action` 标签。

> 目标：不训练 LAM，仅下载官方 checkpoint 做离线提取。

---

## 1. 你将得到什么

- EgoVerse 结构索引：`data/egoverse/index/egoverse_index.jsonl`（已过滤 debug/test/N/A task）
- DreamDojo LAM latent：`data/egoverse/manifests/dreamdojo_latent_actions.parquet`
- 30Hz 直连转换后的 LeRobot 训练集：`data/egoverse_latent_pretrain_lerobot/`
- 按分辨率拆分后的两个数据集：
  - `data/dreamzero-egoverse-480-pretrain/`（640×480 episodes）
  - `data/dreamzero-egoverse-360-pretrain/`（640×360 episodes）

---

## 2. 数据与模型准备

### 2.1 EgoVerse 本地 zarr 数据（beegfs 服务器）

```text
/mnt/beegfs/datasets/boqianli/liboqian_data/EgoVerse_original
```

目录下每个 episode 应至少包含：`<episode_uid>/zarr.json` + `<episode_uid>/images.front_1`

共 ~64,153 episodes，其中约 ~50% 为 debug task，Step 1 的索引脚本会自动过滤。

### 2.2 LAM 权重

- LAM checkpoint：`/mnt/beegfs/heng/DreamDojo/checkpoints/LAM_400k.ckpt`
- 下载：`bash scripts/data/download_lam_checkpoint.sh`
- 来源：[https://huggingface.co/nvidia/DreamDojo](https://huggingface.co/nvidia/DreamDojo)

### 2.3 Python 环境（beegfs 服务器）

```bash
# 创建最小环境（只需运行一次）
bash scripts/data/setup_dreamzero_env_beegfs.sh
# 激活
source /mnt/beegfs/heng/envs/dreamzero/bin/activate
```

---

## 3. 脚本总览

<!-- Historical resource-allocation table omitted. -->

> **最短路径（30Hz 直连）**：Step 1 → Step 2 → Step 3 → Step 4 → Step 5 → **Step 5.5** → Step 6
> 多节点路径：Step 2(2b→2c→2d) → Step 3(3b，先 split_latent_by_shard) → Step 4 → Step 5 → Step 5.5

---

## 4. 端到端步骤

### Step 0: 准备环境和 LAM checkpoint

```bash
cd /mnt/beegfs/heng/DreamZero-private

# 创建 Python 环境
bash scripts/data/setup_dreamzero_env_beegfs.sh

# 下载 LAM checkpoint
bash scripts/data/download_lam_checkpoint.sh
```

### Step 1: 扫描 EgoVerse zarr 并生成索引

自动过滤 task 为 debug/test/N/A/unknown/null/none/empty 的 episode。

```bash
python scripts/data/index_egoverse_zarr_dataset.py \
  --egoverse_root /mnt/beegfs/datasets/boqianli/liboqian_data/EgoVerse_original \
  --output_json data/egoverse/index/egoverse_index.json \
  --output_jsonl data/egoverse/index/egoverse_index.jsonl
```

> `--filter_bad_tasks` 默认开启；加 `--no_filter_bad_tasks` 可关闭。

### Step 2: 用 LAM 提取 30Hz latent action

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/submit_lam_extraction_beegfs.sh
```

- 输出 shards：`data/egoverse/manifests/lam_shards_30hz_24/shard_*.parquet`
- 完成后自动 merge 到 `data/egoverse/manifests/dreamdojo_latent_actions.parquet`
- 支持 resume（kill 后重跑相同命令）

<!-- Historical resource-allocation detail omitted. -->

shard 按 `md5(episode_uid) % 24` 静态分配，三个节点共享 `/mnt/beegfs`：

```bash
# wh4:  shards  0-7
bash scripts/data/submit_lam_extraction_multinode.sh 0
# wh2:  shards  8-15
bash scripts/data/submit_lam_extraction_multinode.sh 1
# wh3:  shards 16-23
bash scripts/data/submit_lam_extraction_multinode.sh 2
```

- 每个 episode 跑完立即落盘到 `shard_<n>_parts/part_*.parquet`，全部完成才 merge 出 `shard_<n>.parquet`
- 支持 resume，kill 只丢正在处理的那 1 个 episode

#### 2c.（可选）重分配尾部慢 shard

静态分配下，少数 shard 因分到的 episode 特别长会严重拖后腿（实测可达 3-4 倍时长）。当大部分 shard 已出 `shard_<n>.parquet`、只剩几个未完成时，把它们的剩余 episode 池化、均分到全部 24 个 GPU 重跑：

```bash
# 1) 在仍有未完成 shard 的节点上 kill 残留进程
pkill -f extract_dreamdojo_latent_actions.py

# 2) 生成重分配列表（任一节点跑一次，写共享盘）
#    --incomplete_shards 填实际未出 final parquet 的 shard id
python scripts/data/redistribute_lam_remaining.py \
  --index_jsonl data/egoverse/index/egoverse_index.jsonl \
  --shard_dir data/egoverse/manifests/lam_shards_30hz_24 \
  --num_shards 24 --incomplete_shards 16,17,18,20,22,23 --total_workers 24

# 3) 三节点各启动 8 个 worker（每个读自己的 list、独立输出，无写冲突，支持 resume）
bash scripts/data/submit_lam_redistribute_multinode.sh 0   # wh4: worker 0-7
bash scripts/data/submit_lam_redistribute_multinode.sh 1   # wh2: worker 8-15
bash scripts/data/submit_lam_redistribute_multinode.sh 2   # wh3: worker 16-23
```

#### 2d. 合并最终结果

```bash
python scripts/data/merge_lam_final.py \
  --shard_dir data/egoverse/manifests/lam_shards_30hz_24 \
  --output_parquet data/egoverse/manifests/dreamdojo_latent_actions.parquet
```

`merge_lam_final.py` 自动汇总三类来源并按 episode 去重：

1. `shard_<n>.parquet` —— 正常跑完的 shard
2. `shard_<n>_parts/part_*.parquet` —— 被 kill 的 shard 已完成的 episode
3. `redist_shards/redist_<k>.parquet` —— 重分配产出（若走了 2c）

> **注意**：旧的 `glob('shard_*.parquet')` 手动 merge 已废弃——它会漏掉 `*_parts/` 和 `redist_shards/`。一律用 `merge_lam_final.py`。

### Step 3: 转 LeRobot（zarr JPEG → MP4，train_ratio=1.0）

> 纯 CPU 任务（ffmpeg 重编码 + 按 `(episode_uid, src_frame_idx)` join latent），**不用 GPU**。
> `episode_idx` 来自从 index JSONL 现建的确定性 `uid_to_idx`，单/多节点产出**逐 episode 完全一致**。
> EgoVerse 是 zarr，不能 symlink，必须 reencode 为 MP4。

<!-- Historical resource-allocation detail omitted. -->

```bash
bash scripts/data/submit_convert_egoverse_beegfs.sh
```

- ⚠️ 脚本里 `LATENT_DIR` 必须指向 **Step 2d 合并后的单 parquet** `dreamdojo_latent_actions.parquet`，**不能**指向 `lam_shards_30hz_24/` 目录（目录会走旧 glob 模式漏掉 parts/redist）
- 输出 `data/egoverse_latent_pretrain_lerobot/`，`--train_ratio 1.0`，`--resume`，日志 `convert_logs/convert.log`

<!-- Historical resource-allocation detail omitted. -->

**前置**：先把合并 parquet 按节点预切（否则三节点会各自全扫 18GB，I/O 严重争抢）：

```bash
python scripts/data/split_latent_by_shard.py \
  --index_jsonl data/egoverse/index/egoverse_index.jsonl \
  --latent_file data/egoverse/manifests/dreamdojo_latent_actions.parquet \
  --num_shards 3
# 产出 dreamdojo_latent_actions_shard{0,1,2}of3.parquet（各 ~1/3）
```

> 校验：三份 episode 集合互斥、并集 = 全量；行数之和 = 合并 parquet 行数；`orphan_rows=0`。

三节点各跑（按 `episode_idx % 3 == node_id` 分片，共享同一 OUTPUT_ROOT，`--resume` 幂等）：

```bash
<!-- Historical resource-allocation detail omitted. -->
bash scripts/data/submit_convert_egoverse_multinode.sh 0   # wh4
bash scripts/data/submit_convert_egoverse_multinode.sh 1   # wh2
bash scripts/data/submit_convert_egoverse_multinode.sh 2   # wh3
```

- 脚本内置 `umask 000` + 启动时 owner `chmod -R a+rwX`，解决跨用户/跨机写共享输出树的 Permission denied
- `--episode_list`/`mf` 预过滤 + Arrow 层先过滤再 materialize + `MANIFEST_BATCH=6000`，把每批 latent 加载从 11min+ 降到 ~2min
- 健康信号：三节点 `uid_to_idx map`/`task_to_idx map` 数值一致；`batch N: episodes=` **各不相同**（各 ~1/3）；无 `Permission denied`
- 完成标志：三节点 `[node N] Done.`，`find .../data -name 'episode_*.parquet' | wc -l` ≈ 索引 episode 数

> info.json 的 `total_episodes/total_frames/total_tasks` 在多节点下是单 shard 局部值——**不用管**，Step 4 的 compact + Step 5.5 的 reconcile 会按实际数据重算。

### Step 4: 按分辨率拆分为两个数据集

```bash
# Dry-run（确认输出目录名）
python scripts/data/split_egoverse_by_resolution.py \
  --src data/egoverse_latent_pretrain_lerobot \
  --dst_name_template "dreamzero-egoverse-{h}-pretrain"

# 确认无误后执行
python scripts/data/split_egoverse_by_resolution.py \
  --src data/egoverse_latent_pretrain_lerobot \
  --dst_name_template "dreamzero-egoverse-{h}-pretrain" \
  --apply
```

输出：
- `data/dreamzero-egoverse-480-pretrain/`
- `data/dreamzero-egoverse-360-pretrain/`

> split 现在会在 copy info.json 后**按该组实际 `(h,w)` 重写所有 video feature 的 shape**（源 info.json 只有一种分辨率，否则低分辨率目录会被误标）。`total_tasks` 仍是全局值，留待 Step 5.5 校正。

拆分后重建连续索引（每个目录各跑一次）：

```bash
for DS in data/dreamzero-egoverse-480-pretrain data/dreamzero-egoverse-360-pretrain; do
  python scripts/data/compact_egoverse_lerobot_idx.py --root "$DS" --apply
done
```

### Step 5: 生成 GEAR 元数据

分别对两个数据集各跑一次：

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/dreamzero-egoverse-480-pretrain \
  --embodiment-tag dream_pretrain_egoverse_480 \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"latent":[0,32]}' \
  --task-key annotation.task \
  --force true

python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/dreamzero-egoverse-360-pretrain \
  --embodiment-tag dream_pretrain_egoverse_360 \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"latent":[0,32]}' \
  --task-key annotation.task \
  --force true
```

### Step 5.5: 收尾——校正 info.json（必跑）

GEAR 不带 `--fps` 时**不写 info.json**，compact 又只重算 episodes/frames/splits，所以
`features.<video>.shape`（split 已设对，此处兜底）和 `total_tasks`（仍是全局值）
需要这一步按实际数据对齐。每个分辨率目录各跑一次：

```bash
for DS in data/dreamzero-egoverse-480-pretrain data/dreamzero-egoverse-360-pretrain; do
  python scripts/data/reconcile_lerobot_info.py --root "$DS"
done
```

- 探测实际 mp4 → 写正确 video shape；数 `tasks.jsonl` 行数 → 写正确 `total_tasks`
- 顺带按实际 parquet/episodes.jsonl 重算 `total_episodes/total_frames/splits`，幂等
- 校验：`shape` 与目录分辨率一致、`total_tasks == len(tasks.jsonl)`

### Step 6: 启动 pretrain

```bash
# Smoke test
PRETRAIN_DATA_ROOT=./data/dreamzero-egoverse-480-pretrain \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain.sh

# 正式训练
PRETRAIN_DATA_ROOT=./data/dreamzero-egoverse-480-pretrain \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain.sh
```

---

## 5. 快速校验

```bash
# LAM latent 行数
python -c "
import pyarrow.parquet as pq
t = pq.read_table('data/egoverse/manifests/dreamdojo_latent_actions.parquet')
print(f'rows: {len(t)}, columns: {t.column_names}')
print(f'episodes: {len(set(t.column(\"episode_uid\").to_pylist()))}')
"

# 数据集分辨率分布（split 前用 dry-run 输出）
python scripts/data/split_egoverse_by_resolution.py \
  --src data/egoverse_latent_pretrain_lerobot \
  --dst_name_template "dreamzero-egoverse-{h}-pretrain"
```

---

## 6. 常见问题

### Q1: 报错提示没有 zarr 包？

```bash
source /mnt/beegfs/heng/envs/dreamzero/bin/activate
pip install zarr
```

### Q2: 为什么有 missing 行？

多数来自 episode 尾部（`boundary_mode=drop`），约 2% 正常。

### Q3: 这个流程会改动原始 zarr 数据吗？

不会。全流程只读原始数据。

### Q4: symlink 模式能用吗？

不能。EgoVerse 是 zarr 格式（JPEG 帧序列），必须重编码为 MP4。

### Q5: filter_bad_tasks 过滤的是哪些 task？

`task_text` 为空或等于以下之一（不区分大小写）：`""`, `"n/a"`, `"test"`, `"debug"`, `"unknown"`, `"null"`, `"none"`。
在 64k episodes 中约 50% 是 debug task。可用 `--no_filter_bad_tasks` 关闭。

### Q6: 两个分辨率数据集的名字怎么来的？

`split_egoverse_by_resolution.py --dst_name_template "dreamzero-egoverse-{h}-pretrain"` 中 `{h}` 会被替换为实际帧高度（480 或 360）。

---

## 7. 已知问题与修复记录

本节记录多节点跑通过程中踩过的坑，所有修复均已落地到上述脚本/步骤。

### LAM 提取

<!-- Historical resource-allocation table omitted. -->

### LeRobot 转换

<!-- Historical resource-allocation table omitted. -->

### 拆分 / 元数据

| # | 症状 | 根因 | 解决 |
|---|------|------|------|
| 11 | 低分辨率目录 info.json `shape` 错（标成源分辨率） | split 原样 copy 源 info.json；compact/GEAR 不碰 shape；GEAR 信 info.json 不探测 mp4 | split 按组重写 video shape（根治）+ `reconcile_lerobot_info.py` 兜底 |
| 12 | info.json `total_tasks` ≠ tasks.jsonl（全局值） | split 后无人重算该字段（GEAR 不带 --fps 不写 info.json） | `reconcile_lerobot_info.py` 按 `len(tasks.jsonl)` 校正（Step 5.5） |

> 11/12 不影响数据本身，但 11 会让训练按错分辨率解码视频——**Step 5.5 必跑**。
> 多节点 info.json 的 `total_episodes/frames/splits` 局部值由 compact（Step 4）+ reconcile（Step 5.5）按实际数据修正，不影响最终结果。
