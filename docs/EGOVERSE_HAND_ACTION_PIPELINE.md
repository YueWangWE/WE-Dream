# EgoVerse 真实手部动作（48-D Hand Pose）提取与训练流程

本文档用于把 EgoVerse zarr 数据集的 **真实手部追踪标注** 提取为 48-D 动作向量，替代之前的 32-D LAM latent action，并转换为可训练的 LeRobot 数据集。

> 与 Latent Pipeline 的区别：不再需要 LAM 模型，直接从 zarr 中的手部追踪数据提取。

---

## 1. 你将得到什么

- EgoVerse 结构索引：`data/egoverse/index/egoverse_index.jsonl`（与 latent pipeline 共用）
- 48-D 手部动作 parquet：`data/egoverse/manifests/hand_action_shards/`
- 转换后的 LeRobot 训练集：
  - `data/egoverse_hand_pretrain_lerobot_360/`（MECKA_BIMANUAL，640×360）
  - `data/egoverse_hand_pretrain_lerobot_480/`（aria/scale，640×480）

---

## 2. 动作表示（48-D Hand Pose）

### 2.1 格式定义

与 EgoDex 完全一致的 48-D 格式，表示双手在 **头部/设备坐标系** 下的姿态（EgoVerse zarr 原始数据存储在 SLAM 世界坐标系，提取时通过 `obs_head_pose` 变换到设备坐标系）：

| 偏移 | 维度 | 内容 | 来源 |
|------|------|------|------|
| 0–2 | 3 | 左手腕 3D 位置 | `left.obs_wrist_pose[:3]` |
| 3–8 | 6 | 左手腕 6D 连续旋转 | `left.obs_wrist_pose[3:7]` (quat wxyz→rot6d) |
| 9–11 | 3 | 左拇指指尖 3D | `left.obs_keypoints` landmark 4 |
| 12–14 | 3 | 左食指指尖 3D | `left.obs_keypoints` landmark 8 |
| 15–17 | 3 | 左中指指尖 3D | `left.obs_keypoints` landmark 12 |
| 18–20 | 3 | 左无名指指尖 3D | `left.obs_keypoints` landmark 16 |
| 21–23 | 3 | 左小指指尖 3D | `left.obs_keypoints` landmark 20 |
| 24–26 | 3 | 右手腕 3D 位置 | `right.obs_wrist_pose[:3]` |
| 27–32 | 6 | 右手腕 6D 连续旋转 | `right.obs_wrist_pose[3:7]` (quat wxyz→rot6d) |
| 33–35 | 3 | 右拇指指尖 3D | `right.obs_keypoints` landmark 4 |
| 36–38 | 3 | 右食指指尖 3D | `right.obs_keypoints` landmark 8 |
| 39–41 | 3 | 右中指指尖 3D | `right.obs_keypoints` landmark 12 |
| 42–44 | 3 | 右无名指指尖 3D | `right.obs_keypoints` landmark 16 |
| 45–47 | 3 | 右小指指尖 3D | `right.obs_keypoints` landmark 20 |

### 2.2 不同 embodiment 类型的处理

| Embodiment | 可用数据 | 处理方式 |
|---|---|---|
| `aria_bimanual` | 双手 keypoints + wrist_pose | 完整 48-D |
| `MECKA_BIMANUAL` | 双手 keypoints + wrist_pose | 完整 48-D |
| `scale` | 双手 keypoints + wrist_pose | 完整 48-D |
| `aria_left_arm` | 仅左手 | 左 24-D + 右 24-D 补零 |
| `aria_right_arm` | 仅右手 | 左 24-D 补零 + 右 24-D |
| `eva_bimanual` | 机器人关节 | **跳过**（无手部追踪） |
| `eva_right_arm` | 机器人关节 | **跳过** |

### 2.3 zarr 零填充处理

EgoVerse zarr 数组末尾可能有零填充。提取时使用 `zarr.json` 中的 `total_frames` 属性截断，只保留有效帧。

### 2.4 四元数到 6-D 旋转的转换

EgoVerse 的 `obs_wrist_pose` 格式为 `(x, y, z, qw, qx, qy, qz)`，其中四元数按 `(qw, qx, qy, qz)` 顺序（wxyz，EgoVerse/Aria 标准约定）。

**坐标变换**：EgoVerse zarr 中所有 pose 和 keypoint 存储在 **SLAM 世界坐标系**（`CONTRIBUTING_DATA.md` §6.1）。提取时使用每帧的 `obs_head_pose`（也是 `xyz + quat(wxyz)`）计算 world-to-head 变换，将所有数据转到 **头部/设备坐标系**（+X 右、+Y 下、+Z 前）：
1. 从 `obs_head_pose` 计算 R_w2h = R_h2w^T，t_w2h = -R_w2h · t_h2w
2. 位置变换：p_head = R_w2h · p_world + t_w2h
3. 旋转变换：R_head = R_w2h · R_world → 取前两列得 6-D 连续表示

这与 EgoDex 使用 `transforms/camera` 做 world-to-camera 变换的逻辑完全对应。

### 2.5 手腕 rot6d 约定对齐（与 EgoDex 统一）

不同 embodiment 的 zarr 数据使用不同的手腕局部坐标系定义：
- **MECKA** (`compute_hand_pose_xyzquat`)：[ulnar, dorsum-mix, distal]（尺侧、掌背混合方向、远端）
- **Aria** (`transform_device_wrist` + `T_ROT_CAM`)：不同的局部帧构造方式
- **Scale** (`_compute_hand_orientation` + `flip_x`)：又一种不同的构造方式

EgoDex (ARKit) 使用 [proximal, dorsum, radial]（近端、掌背、桡侧）。由于各 embodiment 的手腕旋转定义各不相同，**修正矩阵需要按 embodiment 单独推导和应用**。

`extract_egoverse_hand_actions.py`（Step 2）仅完成 world→camera 的坐标系变换，**不** 做任何 rot6d 约定修正。修正在后续的 embodiment-specific 脚本中完成（见 Step 4.5）。

**MECKA 修正后的约定**（以右手为例）：
| 轴 | 方向 | 含义 |
|---|---|---|
| col0 (X/红) | 近端（指向前臂/身体） | proximal |
| col1 (Y/绿) | 掌背方向（垂直于手掌向背面） | dorsum |
| col2 (Z/蓝) | 桡侧（指向拇指方向） | radial |

左手的三个轴方向与右手完全相反（解剖学对称），与 EgoDex 的左手行为一致。

MECKA 使用的修正矩阵：

```python
R_FIX_RIGHT = [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]  # det = +1
R_FIX_LEFT  = [[0, 0, -1], [0,  1,  0], [ 1,  0,  0]]  # det = +1
```

> **注意**：Aria 和 Scale 的修正矩阵尚未推导，需要针对各自的手腕局部帧构造方式单独分析和验证。

### 2.6 Keypoint 排列顺序

`obs_keypoints` 为 (63,) = 21 个 3D keypoint，遵循标准 MANO / Project Aria 顺序：
- 0: 手腕
- 1–4: 拇指 (CMC → MCP → IP → **tip**)
- 5–8: 食指 (MCP → PIP → DIP → **tip**)
- 9–12: 中指 (MCP → PIP → DIP → **tip**)
- 13–16: 无名指 (MCP → PIP → DIP → **tip**)
- 17–20: 小指 (MCP → PIP → DIP → **tip**)

提取时只取 5 个指尖 (indices 4, 8, 12, 16, 20)。

---

## 3. 脚本总览

- `scripts/data/index_egoverse_zarr_dataset.py` — 扫描 EgoVerse zarr 结构（**共用，无需重跑**）
- `scripts/data/extract_egoverse_hand_actions.py` — 提取 48-D 手部动作（仅做 world→camera 变换，**不**做 rot6d 约定修正）
- `scripts/data/convert_30hz_manifest_to_lerobot.py` — 转 LeRobot 训练集（**共用**）
- `scripts/data/convert_lerobot_to_gear.py` — 生成 GEAR 元数据（**共用**）
- `scripts/data/fix_mecka_rot6d_convention.py` — 修正 MECKA 手腕 rot6d 约定（**仅 MECKA**，在 GEAR 转换后运行）
- `scripts/train/pretrain_hand.sh` — 预训练入口

> **最短路径**：Step 1 → Step 2 → Step 2.5 → Step 3 (×2) → Step 4 → Step 4.5 (MECKA) → Step 5

---

## 4. 端到端步骤

### Step 1: 扫描 EgoVerse zarr 并生成索引（已有可跳过）

```bash
# 默认自动使用所有 CPU 核并行（--num_workers 0），速度提升数倍
python scripts/data/index_egoverse_zarr_dataset.py \
  --egoverse_root /mnt/beegfs/datasets/boqianli/liboqian_data/EgoVerse_original \
  --output_json data/egoverse/index/egoverse_index.json \
  --output_jsonl data/egoverse/index/egoverse_index.jsonl

# 可选：手动指定并行进程数（例如 16 进程）
python scripts/data/index_egoverse_zarr_dataset.py \
  --egoverse_root /mnt/beegfs/datasets/boqianli/liboqian_data/EgoVerse_original \
  --output_json data/egoverse/index/egoverse_index.json \
  --output_jsonl data/egoverse/index/egoverse_index.jsonl \
  --num_workers 16

# 串行模式（调试用）
python scripts/data/index_egoverse_zarr_dataset.py \
  --egoverse_root /mnt/beegfs/datasets/boqianli/liboqian_data/EgoVerse_original \
  --output_json data/egoverse/index/egoverse_index.json \
  --output_jsonl data/egoverse/index/egoverse_index.jsonl \
  --num_workers 1
```

### Step 2: 提取 48-D 手部动作

**不需要 GPU**——纯粹从 zarr 手部追踪数据中读取。

**单进程（调试）**：

```bash
python scripts/data/extract_egoverse_hand_actions.py \
  --index_jsonl data/egoverse/index/egoverse_index.jsonl \
  --output_dir data/egoverse/manifests/hand_action_shards \
  --min_frames 50
```

<!-- Historical resource-allocation detail omitted. -->

纯 CPU 操作，通过分片并行可线性加速。
将所有 episode 按 hash 分成 N 份，开 N 个进程各跑一份：

```bash
# 开 8 个并行进程（根据 CPU 核数和磁盘 IO 调整 NUM_SHARDS）
NUM_SHARDS=8
for k in $(seq 0 $((NUM_SHARDS-1))); do
  python scripts/data/extract_egoverse_hand_actions.py \
    --index_jsonl data/egoverse/index/egoverse_index.jsonl \
    --output_dir data/egoverse/manifests/hand_action_shards \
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
python scripts/data/extract_egoverse_hand_actions.py \
  --index_jsonl data/egoverse/index/egoverse_index.jsonl \
  --output_dir data/egoverse/manifests/hand_action_shards \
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

files = sorted(Path('data/egoverse/manifests/hand_action_shards').glob('shard_*.parquet'))
files = [f for f in files if f.stat().st_size > 0]
out = 'data/egoverse/manifests/hand_actions.parquet'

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

### Step 2.5: 按 embodiment 分割 index（区分 360p / 480p）

MECKA_BIMANUAL 的视频分辨率为 640×360，其余人手 embodiment（aria_*、scale）为 640×480。训练时需要分开处理，因此在转 LeRobot 之前先将 index 按 embodiment 拆分为两个文件：

```bash
python3 -c "
import json
f360 = open('data/egoverse/index/egoverse_index_360.jsonl', 'w')
f480 = open('data/egoverse/index/egoverse_index_480.jsonl', 'w')
n360 = n480 = 0
for line in open('data/egoverse/index/egoverse_index.jsonl'):
    rec = json.loads(line)
    if rec.get('error'): continue
    emb = rec.get('embodiment', '')
    if emb == 'MECKA_BIMANUAL':
        f360.write(line); n360 += 1
    elif emb in ('aria_bimanual', 'aria_left_arm', 'aria_right_arm', 'scale'):
        f480.write(line); n480 += 1
f360.close(); f480.close()
print(f'Done. 360p: {n360}, 480p: {n480}')
"
```

产出：
- `data/egoverse/index/egoverse_index_360.jsonl`（MECKA_BIMANUAL，~41K episode）
- `data/egoverse/index/egoverse_index_480.jsonl`（aria + scale，~19K episode）

### Step 3: 分别转 LeRobot（360p / 480p）

> **注意**：EgoVerse 使用 zarr 格式，需要 reencode 模式（必须解码 zarr 帧并重编码为 MP4）。
> 两个分辨率分别转换，各自的 episode_idx 天然从 0 开始连续编号，无需后续 split/compact。

**360p（MECKA_BIMANUAL）**：

```bash
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl data/egoverse/index/egoverse_index_360.jsonl \
  --latent_file data/egoverse/manifests/hand_action_shards \
  --frame_source egoverse_zarr \
  --video_mode reencode \
  --num_workers 64 \
  --output_root data/egoverse_hand_pretrain_lerobot_360 \
  --video_key front \
  --fps 30 \
  --state_dim 1 \
  --chunk_size 1000 \
  --resume \
  --manifest_episode_batch 50000
```

**480p（aria + scale）**：

```bash
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
  --latent_file data/egoverse/manifests/hand_action_shards \
  --frame_source egoverse_zarr \
  --video_mode reencode \
  --num_workers 64 \
  --output_root data/egoverse_hand_pretrain_lerobot_480 \
  --video_key front \
  --fps 30 \
  --state_dim 1 \
  --chunk_size 1000 \
  --resume \
  --manifest_episode_batch 50000
```

#### 并行加速

EgoVerse 的瓶颈在 **zarr 帧读取 + ffmpeg 重编码**，CPU 密集型，因此并行收益比 EgoDex (symlink) 大得多。

**方式 A：进程内多 worker（推荐）**

通过 `--num_workers N` 在每个 batch 内并行重编码多个 episode：

| 参数 | 说明 |
|------|------|
| `--num_workers 0` | 串行（默认，极慢） |
| `--num_workers 64` | 64 路并行（reencode 模式推荐，每个 worker 占 1 CPU + ffmpeg 子进程） |
| `--manifest_episode_batch 100000` | 设大以让每批有足够 episode 喂给 worker pool |

**方式 B：多进程分片（极大规模加速）**

```bash
# 以 360p 为例：8 个进程分片并行，每个内部再开 8 worker（总计 ~64 路并行）
for i in $(seq 0 7); do
  python scripts/data/convert_30hz_manifest_to_lerobot.py \
    --index_jsonl data/egoverse/index/egoverse_index_360.jsonl \
    --latent_file data/egoverse/manifests/hand_action_shards \
    --frame_source egoverse_zarr \
    --video_mode reencode \
    --output_root data/egoverse_hand_pretrain_lerobot_360 \
    --video_key front \
    --fps 30 \
    --state_dim 1 \
    --chunk_size 1000 \
    --manifest_episode_batch 10000 \
    --num_workers 8 \
    --shard_idx $i \
    --num_shards 8 \
    --resume &
done
wait
```

> **注意**：多 shard 模式下必须使用 `--resume`，不能用 `--overwrite`（否则后启动的进程会删除先启动进程的输出）。
> 只有 `--shard_idx 0` 会写 `meta/info.json`，其余 shard 仅写 data + video 文件。

说明：
- `--latent_file` 指向 shard 目录（脚本自动识别 `hand_action` 列名，inner join 自动排除无 hand_action 的 eva episode）
- `--video_mode reencode`：zarr 帧必须重编码为 MP4（EgoVerse 无现成 mp4 文件）

### Step 4: 生成 GEAR 元数据

**360p 子集**：

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/egoverse_hand_pretrain_lerobot_360 \
  --embodiment-tag hand_pretrain_egoverse_360 \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"hand_pose":[0,48]}' \
  --task-key annotation.task \
  --force true
```

**480p 子集**：

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/egoverse_hand_pretrain_lerobot_480 \
  --embodiment-tag hand_pretrain_egoverse_480 \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"hand_pose":[0,48]}' \
  --task-key annotation.task \
  --force true
```

### Step 4.5: 修正手腕 rot6d 约定（按 embodiment 单独执行）

Step 2 提取的 48-D 动作仅完成了 world→camera 坐标系变换，手腕 rot6d 的局部帧约定保留了各 embodiment 原始定义。此步骤按 embodiment 分别应用修正矩阵，将 rot6d 约定对齐到 EgoDex。

> **执行时机**：在 Step 4（GEAR 转换）之后运行，因为 GEAR 转换不修改 `action` 列数值。

**MECKA（360p）**：

```bash
python scripts/data/fix_mecka_rot6d_convention.py \
  --data_root data/egoverse_hand_pretrain_lerobot_360 \
  --num_workers 16
```

预览模式（只检查不修改文件）：

```bash
python scripts/data/fix_mecka_rot6d_convention.py \
  --data_root data/egoverse_hand_pretrain_lerobot_360 \
  --num_workers 16 \
  --dry_run
```

> **⚠ 仅限 MECKA 数据**：`fix_mecka_rot6d_convention.py` 使用的 `R_FIX_RIGHT`/`R_FIX_LEFT` 是专门为 MECKA 推导的，**不适用于** Aria 和 Scale。Aria 和 Scale 的修正矩阵需根据各自的手腕局部帧构造方式单独推导。

**Aria / Scale（480p）**：

> TODO：需分别推导 Aria 和 Scale 的修正矩阵，编写对应的 fix 脚本。

### Step 5: 启动 pretrain

```bash
HAND_PRETRAIN_DATA_EGOVERSE_360=./data/egoverse_hand_pretrain_lerobot_360 \
HAND_PRETRAIN_DATA_EGOVERSE_480=./data/egoverse_hand_pretrain_lerobot_480 \
SMOKE_TEST=1 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/pretrain_hand.sh
```

---

## 5. 校验与可视化

### 5.1 数值检查

```bash
python -c "
import pyarrow.parquet as pq
t = pq.read_table('data/egoverse/manifests/hand_actions.parquet')
print(f'rows: {len(t)}, columns: {t.column_names}')
print(f'episodes: {len(set(t.column(\"episode_uid\").to_pylist()))}')
import numpy as np
actions = np.array(t.column('hand_action').to_pylist()[:10])
print(f'action shape: {actions.shape}')
print(f'action range: [{actions.min():.4f}, {actions.max():.4f}]')
"
```

### 5.2 LeRobot 数据集完整性检查

转换完成后检查文件数量和一致性：

```bash
python -c "
from pathlib import Path
import json

root = Path('data/egoverse_hand_pretrain_lerobot_360')  # 或 _480
info = json.load(open(root / 'meta/info.json'))
total_ep = info['total_episodes']
chunk_size = info.get('chunks_size', 1000)

parquets = sorted(root.glob('data/chunk-*/episode_*.parquet'))
videos = sorted(root.glob('videos/chunk-*/observation.images.front/episode_*.mp4'))

print(f'info.json total_episodes: {total_ep}')
print(f'parquet files: {len(parquets)}')
print(f'video files:   {len(videos)}')
print(f'match: {len(parquets) == len(videos) == total_ep}')

# 检查是否有残留 .tmp 文件
tmps = list(root.rglob('*.tmp'))
print(f'tmp files: {len(tmps)}' + (' (clean!)' if not tmps else ' (WARNING: orphans!)'))
"
```

### 5.3 单 episode 检查（parquet + 视频帧数对齐）

```bash
python -c "
import pyarrow.parquet as pq, cv2
from pathlib import Path

root = Path('data/egoverse_hand_pretrain_lerobot_360')
ep_idx = 0  # 改为要检查的 episode
chunk = ep_idx // 1000

pq_path = root / f'data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet'
vid_path = root / f'videos/chunk-{chunk:03d}/observation.images.front/episode_{ep_idx:06d}.mp4'

t = pq.read_table(pq_path)
print(f'parquet rows: {len(t)}, columns: {t.column_names}')

import numpy as np
actions = np.array(t.column('action').to_pylist(), dtype=np.float32)
print(f'action shape: {actions.shape}')
print(f'action range: [{actions.min():.4f}, {actions.max():.4f}]')

# 检查零填充比例（某一手全零 = 缺失手）
left_zero = np.all(np.abs(actions[:, :24]) < 1e-6, axis=1).mean()
right_zero = np.all(np.abs(actions[:, 24:]) < 1e-6, axis=1).mean()
print(f'left hand zero ratio:  {left_zero:.1%}')
print(f'right hand zero ratio: {right_zero:.1%}')

cap = cv2.VideoCapture(str(vid_path))
vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()
print(f'video: {vid_w}x{vid_h}, {vid_frames} frames')
print(f'parquet-video match: {len(t) == vid_frames}')
"
```

### 5.4 可视化验证（投影手部关键点到视频）

经 `extract_egoverse_hand_actions.py` 提取后，48-D 手部动作已在各 embodiment 的 **RGB 相机坐标系** 下（`obs_head_pose` 对三种 embodiment 均编码了 RGB 相机位姿），只需使用各自的相机内参即可投影到视频帧上。

脚本 `scripts/data/visualize_egoverse_hand_actions_on_video.py` 内置了各 embodiment 的相机内参（来源：`EgoVerse/egomimic/utils/egomimicUtils.py`），通过 `--embodiment` 参数选择：

| `--embodiment` | 适用数据集 | 分辨率 |
|---|---|---|
| `mecka` | 360p (MECKA_BIMANUAL) | 640×360 |
| `aria` | 480p (aria_*) | 640×480 |
| `scale` | 480p (scale) | 640×480 |

```bash
# 360p MECKA — 随机采样 5 个 episode，每个最多渲染 300 帧
python scripts/data/visualize_egoverse_hand_actions_on_video.py \
  --dataset_root data/egoverse_hand_pretrain_lerobot_360 \
  --embodiment mecka \
  --output_dir data/egoverse_hand_viz_360 \
  --num_episodes 5 \
  --max_frames 300 \
  --seed 42

# 480p Aria — 指定特定 episode
python scripts/data/visualize_egoverse_hand_actions_on_video.py \
  --dataset_root data/egoverse_hand_pretrain_lerobot_480 \
  --embodiment aria \
  --output_dir data/egoverse_hand_viz_480 \
  --episode_ids 0 100 500 1000

# 480p Scale
python scripts/data/visualize_egoverse_hand_actions_on_video.py \
  --dataset_root data/egoverse_hand_pretrain_lerobot_480 \
  --embodiment scale \
  --output_dir data/egoverse_hand_viz_480_scale \
  --num_episodes 5
```

输出为带标注的 MP4 视频，每帧绘制：

- 绿色圆点 = 左手腕，蓝色圆点 = 右手腕
- 彩色小圆点 = 各指尖（紫色=拇指，红色=食指，白色=中指，黄绿=无名指，青色=小指）
- 手腕到各指尖的连线
- 手腕处的 RGB 坐标轴（表示 6D 旋转）

投影点准确覆盖视频中手的位置即表示坐标变换和数据提取正确。

> **注意**：480p 数据集混合了 aria 和 scale 两种 embodiment，它们的内参不同。如需精确校验 scale episode，需单独用 `--embodiment scale` 并通过 `--episode_ids` 指定 scale 的 episode（可从 index jsonl 中筛选）。

---

## 6. 与 EgoDex 的差异

| | EgoDex | EgoVerse |
|---|---|---|
| 原始格式 | HDF5, SE(3) 4×4 矩阵 | zarr, 3D keypoints + 7D wrist pose |
| 坐标系 | 世界坐标系 → 需转到相机坐标系 | SLAM 世界坐标系 → 通过 obs_head_pose 转到设备坐标系 |
| 手部关节数 | 25/手（完整手指骨架） | 21/手（Project Aria 标准） |
| 旋转表示 | 3×3 旋转矩阵 → rot6d | 四元数 (qw,qx,qy,qz) → rotmat → rot6d → 后处理 R_fix 对齐（按 embodiment） |
| 双手数据 | 全部双手 | 大多双手，少量单手 |
| eva 机器人 | 无 | 有，已跳过 |
| 零填充 | 无 | 部分 episode 末尾有，已用 total_frames 截断 |

---

## 7. 常见问题

### Q1: eva 类型的 episode 为什么跳过？
eva 是机器人臂的数据（6-DOF 关节+夹爪），没有人手追踪数据，无法提取 48-D 手部姿态。如需使用，应单独设计其 action 格式。

### Q2: 单手 episode 怎么处理？
缺失手的 24 维全部补零。模型训练时可通过 attention mask 或 loss masking 来忽略零值手的损失，但目前默认不做特殊处理。

### Q3: 坐标范围大致是多少？
不同 embodiment 类型坐标范围差异较大（aria ~[-0.8, 0.3]m, scale ~[0, 12]m）。q99 归一化会自动处理这些差异。

### Q4: 与 EgoDex 的 48-D 可以混合训练吗？
可以。两个数据集的 48-D 格式完全一致（wrist pos + rot6d + 5 fingertips），坐标系也都在相机/设备坐标系下。手腕 rot6d 的局部坐标系约定需通过各 embodiment 的 R_FIX 后处理对齐到 EgoDex（MECKA 已完成，Aria/Scale 待推导）。训练时使用不同的 `embodiment_tag` 区分。

---

## 8. 上传数据集到 HuggingFace

EgoVerse 处理后的 LeRobot 数据集结构与 EgoDex 相同（chunk 分目录），可复用同一个上传脚本 `scripts/data/upload_egodex_chunked.sh`，只需替换参数。

### 360p MECKA_BIMANUAL 上传

```bash
# 串行上传（最安全）
bash scripts/data/upload_egodex_chunked.sh \
  --data-dir /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360 \
  --repo Boqian-Li/WAM_Psi_Egoverse_dataset

# 2 个 chunk 并行上传（加快速度，建议 ≤3 避免触发速率限制）
bash scripts/data/upload_egodex_chunked.sh \
  --data-dir /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360 \
  --repo Boqian-Li/WAM_Psi_Egoverse_dataset \
  --parallel 2

# 断点续传：从第 20 个 chunk 继续
bash scripts/data/upload_egodex_chunked.sh \
  --data-dir /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360 \
  --repo Boqian-Li/WAM_Psi_Egoverse_dataset \
  --parallel 2 \
  --start-chunk 20

# 预览模式（只打印命令，不实际上传）
bash scripts/data/upload_egodex_chunked.sh \
  --data-dir /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360 \
  --repo Boqian-Li/WAM_Psi_Egoverse_dataset \
  --dry-run
```

### 480p Aria Scale 上传

```bash
bash scripts/data/upload_egodex_chunked.sh \
  --data-dir /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/EgoVerse_hand_pretrain_lerobot_aria_scale_480 \
  --repo Boqian-Li/WAM_Psi_Egoverse_dataset \
  --parallel 2
```

### 注意事项

- `REMOTE_PREFIX`（远端目录名）默认取 `--data-dir` 的最后一级目录名（如 `EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360`），无需额外指定。如需自定义，可通过 `--remote-prefix` 参数覆盖。
- 确保已 `huggingface-cli login` 且对目标 repo 有写权限。
- 建议在 tmux 中运行，上传 42 个 chunk（360p）预计需要数小时。
- 每个 chunk 上传失败会自动重试最多 5 次（指数退避），无需手动干预。
- `--start-chunk` 可用于断点续传，已上传的 chunk 重复上传不会出错（HuggingFace 会覆盖相同路径的文件）。
