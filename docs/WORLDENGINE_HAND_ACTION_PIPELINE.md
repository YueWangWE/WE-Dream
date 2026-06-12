# WorldEngine（Safari "Ara"）真实手部动作（48-D Hand Pose）提取与训练流程

本文档把 WorldEngine 人类示范采集（`*.mcap`）数据集的 **真实手部追踪标注** 提取为
48-D 动作向量（与 EgoDex / EgoVerse 完全一致的格式），并转换为可训练的 LeRobot 数据集。

> 与 Latent Pipeline 的区别：不需要 LAM 模型，直接从 mcap 的 `/hand/tracking/*` 关键点提取。
>
> ⚠ **当前状态**：这是面向 *data sample* 的基础流程，跑通后需要可视化校验并迭代（尤其是
> 手腕 rot6d 约定、相机/视频选择，见 §2.6 与 §7）。等拿到全量数据，只需改各脚本起点的
> 数据路径即可。

---

## 1. 数据格式速览（一条 mcap == 一个 episode）

每个 `*.mcap` 是一段录制 segment，由 `mcap-protobuf-support` 写入，**protobuf + zstd**。
所有主要 topic 在 **30 Hz** 下帧锁定（`log_time` 完全一致），因此按 `log_time` 排序后逐帧对齐。

| topic | schema / 编码 | 含义 |
|---|---|---|
| `/headcam_original/image` | foxglove.CompressedVideo（**av1**） | 前向第一视角 RGB（1920×1080） |
| `/image/camera/down/{l,r}view/image` | foxglove.CompressedVideo（av1） | 朝下立体相机（1280×720，能清楚看到双手） |
| `/hand/tracking/{left,right}` | safari_sdk … Trackers | **21 个命名 3D 手部关键点 + 手腕朝向四元数**（pelvis 系） |
| `/scene/head/pose` | foxglove.PoseInFrame | 头部 / SLAM 相机位姿（pelvis 系） |
| `/scene/slam/camera_pose` | foxglove.PoseInFrame | == head pose |
| `/plot/confidence` | jsonschema | 每手三角化置信度（left/right ∈ [0,1]） |
| `/session` | safari_sdk Session | 设备/采集元数据（device_type="Ara" 等） |

**关键点命名顺序**（每手 21 个，MediaPipe / MANO）：

```
0  *_wrist  (带 orientation_xyzw)
1-4   *_thumb_{cmc,mcp,ip,tip}
5-8   *_index_{mcp,pip,dip,tip}
9-12  *_middle_{mcp,pip,dip,tip}
13-16 *_ring_{mcp,pip,dip,tip}
17-20 *_pinky_{mcp,pip,dip,tip}
```

5 个指尖即 `*_thumb_tip / *_index_tip / *_middle_tip / *_ring_tip / *_pinky_tip`（提取时按
**名字**直接取，不依赖索引）。

> **坐标系**：mcap 里所有手部关键点和位姿都在 **pelvis（骨盆）** 系。提取时用每帧
> `/scene/head/pose` 把它们变换到 **头部/相机系**（pelvis 充当 EgoVerse 文档里的 "world"），
> 与 EgoDex/EgoVerse 的 48-D 约定对齐。

---

## 2. 动作表示（48-D Hand Pose）

### 2.1 格式定义（与 EgoDex / EgoVerse 完全一致）

每帧一个 48-D 向量，双手在 **头部/相机系** 下：

| 偏移 | 维度 | 内容 | 来源 |
|------|------|------|------|
| 0–2 | 3 | 左手腕 3D 位置 | `left_wrist.position`（pelvis→head） |
| 3–8 | 6 | 左手腕 6D 连续旋转 | `left_wrist.orientation_xyzw` → rotmat →（pelvis→head）→ rot6d |
| 9–11 | 3 | 左拇指指尖 | `left_thumb_tip` |
| 12–14 | 3 | 左食指指尖 | `left_index_tip` |
| 15–17 | 3 | 左中指指尖 | `left_middle_tip` |
| 18–20 | 3 | 左无名指指尖 | `left_ring_tip` |
| 21–23 | 3 | 左小指指尖 | `left_pinky_tip` |
| 24–47 | 24 | 右手（同上结构） | `right_*` |

### 2.2 坐标系转换

每帧用 `/scene/head/pose`（在 pelvis 系的位姿 `T_ph`）：
1. `R_w2h = R_ph^T`，`t_w2h = -R_w2h · t_ph`（pelvis→head）
2. 位置：`p_head = R_w2h · p_pelvis + t_w2h`
3. 旋转：`R_head = R_w2h · R_pelvis` → 取前两列得 6-D 表示

> **注意：`/scene/head/pose` 实为 `head_cam`（前向相机）位姿，不是骨架"head"关节。**
> 经 `/scene/tf` 核对：`/scene/head/pose` 的值与 `/scene/slam/camera_pose` 逐位相等，也等于
> `pelvis→head_cam` 变换（而骨架 `pelvis→head` 关节是单位旋转、平移不同）。因此变换后的 48-D
> **就在 head_cam 相机系下**（+X 右 / +Y 下 / +Z 前），与 EgoDex 的 camera-frame 约定一致——已用
> §5.3 的投影可视化确认关键点准确落在画面中的手上。

### 2.3 6-D 连续旋转表示

采用 Zhou et al. (CVPR 2019)，取旋转矩阵前两列（避免四元数/欧拉角不连续）。

### 2.4 四元数约定

foxglove 与 safari_sdk 的 orientation 均为 **(x, y, z, w)**（xyzw）。提取脚本用
`quat_xyzw_to_rotmat` 转换（注意与 EgoVerse 的 wxyz 不同）。

### 2.5 缺失帧 / 坏帧处理（本数据集观察到的情况）

逐手、逐帧判定为「缺失」并把该手 **24-D 全部清零**（在 head frame 下，与 EgoVerse 一致），触发条件：

| 条件 | 来源 | data sample 中的表现 |
|---|---|---|
| 手腕 tracker `status != ACTIVE` | `/hand/tracking/*` | sample 全 ACTIVE |
| 手腕 `metadata.is_quality_bad == True` | 同上 | sample 全 False |
| 缺少 21 个命名关键点之一 | 同上 | sample 全齐 |
| 三角化置信度 `< --min_confidence` | `/plot/confidence` | 右手有 ~16 帧 conf==0（默认阈值 1e-6 会清零） |
| 变换后位置 outlier `max(\|pos\|) > --outlier_threshold` | 后处理 | sample 无（手部位置 ~0.5m） |

> 全部 topic 帧锁定且数量一致（视频帧数 == 手部消息数 == 头部位姿数），所以 **不存在
> 时间轴级别的缺失帧**；缺失只发生在「某帧某手质量差」这一粒度。两个 sample 的实测：
> 左手 0% 清零，右手 0.23% 清零（来自 conf==0）。

### 2.6 手腕 rot6d 约定（位置已验证；混训对齐待定）

`extract_worldengine_hand_actions.py` 仅做 pelvis→head 的坐标变换，**不**做 embodiment-specific
的手腕局部帧 "R_FIX" 对齐（EgoVerse 文档 §2.5 对 MECKA/Aria/Scale 各有一套）。

- **位置**：§5.3 投影可视化已确认手腕/指尖关键点准确落在画面中的手上 → 平移与相机系约定正确。
- **手腕朝向 rot6d**：EgoDex / EgoVerse 提取里**左右手用同一套处理、无左右专属 R_FIX**；它们的左右一致性
  来自源数据（ARKit）的手腕局部帧约定。WorldEngine 实测**右手与 EgoDex/EgoVerse 约定一致，左手不一致**
  （源数据左手腕四元数疑似镜像/不同约定；两手旋转 det 均为 +1，故是一个固有**旋转**之差，非纯镜像）。

**已加入可调 R_FIX 机制**（`extract_worldengine_hand_actions.py`）：

- `_RFIX_PRESETS = {none, x180, y180, z180}`（均为绕局部轴 180° 的合法旋转），通过
  `--left_rfix / --right_rfix` 选择，按 `R_wrist_head_fixed = R_wrist_head @ R_FIX` 右乘到手腕局部帧。
  **默认 `none`（不改），待用 §5.3 工具确定左手正确翻转后再设。**
- 确定方法：用 `visualize_..._on_video.py` 的 `--left_rfix {x180,y180,z180}` **只改可视化手腕轴**（不改数据），
  对照右手/EgoDex 约定肉眼选出让左手轴朝向一致的那个；确定后把同一值传给提取脚本的 `--left_rfix` 重抽。
- 若需要与 EgoDex/EgoVerse **数值**严格对齐，最好拿它们已转换的数据集做逐帧比对（本机暂无该数据）。

---

## 3. 环境与脚本总览

### 3.1 依赖（解析 mcap 需要）

```bash
source /mnt/beegfs/shared/use-miniforge.sh
conda activate /mnt/beegfs/scratch/boqianli/envs/dreamzero
pip install mcap mcap-protobuf-support protobuf
# 系统 ffmpeg 需带 libdav1d（解 av1）+ libx264（重编码），节点自带的 /usr/bin/ffmpeg 已满足
```

### 3.2 脚本

| 脚本 | 用途 |
|---|---|
| `scripts/data/worldengine_mcap_utils.py` | 共用：mcap 读取 / 四元数 / rot6d / 手部解析 |
| `scripts/data/index_worldengine_mcap.py` | 扫描 mcap 目录 → 索引（**共用**，latent 也用） |
| `scripts/data/export_worldengine_videos.py` | mcap av1 → per-episode mp4 + mp4 索引（**共用**） |
| `scripts/data/extract_worldengine_hand_actions.py` | 提取 48-D 手部动作（分片 / resume） |
| `scripts/data/convert_30hz_manifest_to_lerobot.py` | 转 LeRobot（**复用 EgoDex mp4 路径**） |
| `scripts/data/convert_lerobot_to_gear.py` | 生成 GEAR 元数据（**共用**） |
| `scripts/data/visualize_worldengine_hand_actions_on_video.py` | 投影可视化校验（§5.3，区分 OK/缺失/出框） |

> **设计思路**：先把 av1 视频导成 mp4，之后所有下游就和 **EgoDex（`--frame_source mp4`）** 完全一样，
> 最大化复用现成脚本。

> **最短路径**：Step 1 → Step 2 → Step 3 → Step 4 → Step 5

---

## 4. 端到端步骤

> 下面以 data sample 目录为起点。拿到全量数据后，只需把 `--mcap_root` 换成全量目录。

```bash
cd /mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private
ROOT=/mnt/beegfs/datasets/gt_wam_data/worldengine_data_sample   # ← 全量时改这里
```

### Step 1: 扫描 mcap 生成索引

```bash
python scripts/data/index_worldengine_mcap.py \
  --mcap_root "$ROOT" \
  --output_json data/worldengine/index/worldengine_index.json \
  --output_jsonl data/worldengine/index/worldengine_index.jsonl \
  --mp4_root data/worldengine/videos_headcam \
  --num_workers 0
```

产出每条记录含 `episode_uid / mcap_path / num_frames / fps / image_{w,h} / device_type / 
has_front_camera`，以及计划中的 `mp4_path`（待 Step 2 生成）。

### Step 2: 导出 per-episode MP4（av1 → h264）

```bash
python scripts/data/export_worldengine_videos.py \
  --index_jsonl data/worldengine/index/worldengine_index.jsonl \
  --output_dir data/worldengine/videos_headcam \
  --output_index_jsonl data/worldengine/index/worldengine_index_mp4.jsonl \
  --video_topic /headcam_original/image \
  --codec h264 --preset veryfast --threads 4 \
  --num_workers 2 \
  --resume
```

- mcap 视频是 **逐帧 av1**：脚本把每帧 OBU 拼成 AV1 low-overhead 流，再用 ffmpeg 处理。
- `--codec h264`（默认）：解 av1 后重编码 h264 —— **OpenCV / decord 无法解码 av1**，下游
  LAM 提取、convert、训练 loader 都依赖 h264，所以默认必须 h264。
- `--codec copy`：无损 remux 成 av1 mp4（最快最小），**仅当你的整条链路都能读 av1 时**才用。
- 产出 `worldengine_index_mp4.jsonl`（EgoDex 兼容：`mp4_path / mp4_exists / num_frames / 
  has_front_camera / task_text`），供 Step 3、Step 4 使用。
- 多节点：用 `--shard_idx/--num_shards`，各 shard 写 `*.shardNNNN.jsonl`，跑完拼接。

**编码提速（重要）**：h264 重编码是 CPU 瓶颈，且 **H100 / A100 无 NVENC 硬件编码器**，无法用 GPU 编码，
只能用 CPU x264。提速旋钮：

- `--preset`：`veryfast`（默认）比 `fast` 快约 2–3 倍；要更快可用 `ultrafast`（文件更大、画质略降）。
- `--threads N` + `--num_workers M`：让 `N×M ≈ 核数`，避免多个 ffmpeg 抢核。例如 8 核节点、2 个
  episode：`--num_workers 2 --threads 4`。
- `--scale_width W`：降分辨率（如 `--scale_width 960`）是最大提速杠杆，LAM / 训练本来也会 resize。
  ⚠ **但若要做手部关键点可视化校验，导出时不要降分辨率**（保持原始 `image_width/height`），否则叠加
  投影坐标时还要换算缩放比例。
- 全量数据：export 的吞吐 = `节点数 × 核数 / 每 episode 编码耗时`，用 `--shard_idx/--num_shards` 横向扩展。

> **ffmpeg 不在 PATH 时**：部分计算节点（如某些 h100 节点）没有 `/usr/bin/ffmpeg`，会报
> `FileNotFoundError: 'ffmpeg'`。脚本已自动回退到 `imageio_ffmpeg` 自带的静态 ffmpeg（在 beegfs 上、
> 所有节点可用，含 `obu` demuxer + libdav1d + libx264），无需手动处理；也可用 `--ffmpeg /path/to/ffmpeg`
> 或 `export FFMPEG=...` 显式指定。

> 视频默认用 **前向头戴相机 `/headcam_original/image`**（1920×1080）。如需朝下相机（手更清晰）
> 改 `--video_topic /image/camera/down/lview/image`（同时 Step 3 的 `--video_topic` 要一致）。

### Step 3: 提取 48-D 手部动作

**不需要 GPU**，纯 CPU 读 mcap。

单进程（调试）：

```bash
python scripts/data/extract_worldengine_hand_actions.py \
  --index_jsonl data/worldengine/index/worldengine_index.jsonl \
  --output_dir data/worldengine/manifests/hand_action_shards \
  --video_topic /headcam_original/image \
  --min_frames 50
```

<!-- Historical resource-allocation detail omitted. -->

```bash
NUM_SHARDS=8
for k in $(seq 0 $((NUM_SHARDS-1))); do
  python scripts/data/extract_worldengine_hand_actions.py \
    --index_jsonl data/worldengine/index/worldengine_index.jsonl \
    --output_dir data/worldengine/manifests/hand_action_shards \
    --video_topic /headcam_original/image \
    --min_frames 50 \
    --min_confidence 1e-6 \
    --outlier_threshold 2.0 \
    --shard_idx $k --num_shards $NUM_SHARDS --resume &
done
wait
```

- 输出 `shard_0000.parquet ...`，列 `(episode_uid, src_frame_idx, hand_action[48])`。
- 帧数与顺序和 Step 2 导出的 mp4 **完全一致**（同一 video-topic 时间轴）。
- `--resume` 跳过已完成 episode。

### Step 4: 转 LeRobot（复用 EgoDex mp4 路径）

```bash
python scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl data/worldengine/index/worldengine_index_mp4.jsonl \
  --latent_file data/worldengine/manifests/hand_action_shards \
  --frame_source mp4 \
  --video_mode symlink \
  --output_root data/worldengine_hand_pretrain_lerobot \
  --video_key front \
  --fps 30 \
  --state_dim 1 \
  --chunk_size 1000 \
  --overwrite \
  --manifest_episode_batch 5000 \
  --task_text_fallback "human hand manipulation demonstration"
```

- `--latent_file` 指向 hand_action shard 目录，脚本自动识别 `hand_action` 列。
- `--video_mode symlink`：软链接到 Step 2 的 mp4（极速、零额外空间）。可移植/上传用 `copy`。
- 自动按 `(episode_uid, src_frame_idx)` inner-join 手部动作与帧。

### Step 5: 生成 GEAR 元数据

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/worldengine_hand_pretrain_lerobot \
  --embodiment-tag hand_pretrain_worldengine \
  --state-keys '{"proprio":[0,1]}' \
  --action-keys '{"hand_pose":[0,48]}' \
  --task-key annotation.task \
  --force true
```

> `hand_pretrain_worldengine` 已注册在 `groot/vla/data/schema/embodiment_tags.py` 与
> `convert_lerobot_to_gear.py` 的 `VALID_EMBODIMENT_TAGS`。
>
> **训练时**还需在 `groot/vla/model/dreamzero/transform/dreamzero_cotrain.py` 给该 tag 加上
> 与 hand_pretrain 系列一致的 projector / 归一化映射（属于训练阶段，超出本数据处理文档范围）。

---

## 5. 校验与可视化

### 5.1 数值检查

```bash
python -c "
import pyarrow.parquet as pq, numpy as np
t = pq.read_table('data/worldengine/manifests/hand_action_shards/shard_0000.parquet')
a = np.array(t.column('hand_action').to_pylist(), dtype=np.float32)
print('rows', len(t), 'shape', a.shape, 'range', a.min(), a.max())
L, R = a[:, :24], a[:, 24:]
print('left zero-frame %', np.all(np.abs(L)<1e-6,axis=1).mean())
print('right zero-frame %', np.all(np.abs(R)<1e-6,axis=1).mean())
"
```

data sample 实测：range≈[-1,1]，手腕位置均值 ~[0.02,0.03,0.37]m（头前方），rot6d 列范数=1。

### 5.2 LeRobot 完整性检查

```bash
python -c "
import json, pyarrow.parquet as pq
from pathlib import Path
root=Path('data/worldengine_hand_pretrain_lerobot')
info=json.load(open(root/'meta/info.json'))
pqs=sorted(root.glob('data/chunk-*/episode_*.parquet'))
vids=sorted(root.glob('videos/chunk-*/observation.images.front/episode_*.mp4'))
print('total_episodes', info['total_episodes'], 'parquet', len(pqs), 'video', len(vids))
print('action shape', info['features']['action']['shape'])
print('video shape', info['features']['observation.images.front']['shape'])
print('ep0 rows', len(pq.read_table(pqs[0])))
"
```

### 5.3 投影可视化

脚本：`scripts/data/visualize_worldengine_hand_actions_on_video.py`。把 48-D 关键点（head_cam 系 3D）
用**从源 mcap 读到的真实内参**（`/headcam_original/intrinsics`，通过 `source_episode_uid → mcap_path`
映射）针孔投影回视频帧，并叠加手腕坐标轴。

```bash
python scripts/data/visualize_worldengine_hand_actions_on_video.py \
  --dataset_root data/worldengine_hand_pretrain_lerobot \
  --index_jsonl  data/worldengine/index/worldengine_index_mp4.jsonl \
  --output_dir   data/worldengine_hand_viz \
  --num_episodes 2 --max_frames 300
```

实测：关键点准确贴合画面中的双手 → 确认 head_cam 相机系约定正确（§2.2）。

可选参数：
- `--start_frame N`：从第 N 帧开始渲染（直接跳到缺失/出框段，秒出，不用渲整段）。
- `--distortion`：投影时套用真实 Brown-Conrady 畸变（默认关=针孔）。实测该 headcam 畸变在画面中部仅
  ~20px、边缘更大；**偏移主因不是内参/畸变**，更多是广角镜头残差 + 3D点与可见手表面的视差。
- `--left_rfix / --right_rfix {none,x180,y180,z180}`：**仅改可视化的手腕坐标轴朝向**（不改关键点/数据），
  用来肉眼试出左手 rot6d 应做的翻转（§2.6）。例如：`--left_rfix x180`。
- 轴颜色：`X=红 Y=绿 Z=蓝（BGR）`，与 EgoDex / EgoVerse 可视化完全一致。

#### ⚠ 三种手部状态如何可视化（务必留意，否则会忽略这些关键细节）

脚本对**每只手、每一帧**分三种状态、**用不同方式画**，绝不静默丢弃：

| 状态 | 触发条件 | 画面表现 |
|---|---|---|
| **正常 OK** | 该手 24-D 非全 0 且手腕投影在画面内 | 绿/蓝色 HUD `L/R: OK (n/5 tips in frame)`；画手腕点+指尖点+连线+手腕坐标轴。落在画面外的个别指尖**不画**（无法画到画面外），并在 HUD 标 `n/5` |
| **缺失（全 0 清零）** | 该手整 24-D **精确等于 0**（§2.5 的 status/quality/conf/离群导致）| **灰色** HUD `L/R: MISSING (zero-filled)` + 该侧灰色边条；**完全不投影任何点**（0 不是真实位置，绝不画成原点处的"假手"）|
| **跑出视野 OOF** | 该手被跟踪（非 0）但手腕投影在**相机后方（z≤0）** 或**画面矩形外** | **橙色** HUD `L/R: OUT OF FOV (behind cam / off-image)`；off-image 时从画面中心画一条**黄色箭头**指向被裁剪的手腕方向；点不画（画不到画面外）|

每个 episode 处理完会在 stdout 打印各状态帧数统计，例如 `R states: {'ok': 1915, 'missing': 10}`，
可量化缺失/出框比例。

> 关键区分：**MISSING（全 0）≠ OOF（出框）**。前者是"没有数据/被判坏"（不投影），后者是"有数据但
> 不在画面里"（标方向箭头）。两者 HUD 颜色不同（灰 vs 橙），不会混淆。
> 备注：投影为针孔模型，**忽略 Brown-Conrady 畸变**（系数很小，仅作约定/位置校验用，非测量级）。

> ℹ headcam（前向，FOV 较大）双手通常在视野内；朝下相机（down/lview）看手更清楚但 FOV 小、更易 OOF。
> 做可视化时**导出 mp4 不要降分辨率**（见 Step 2），否则内参需按比例换算（脚本已按视频/内参分辨率自动缩放，
> 但原分辨率最省心）。

---

## 6. 与 EgoDex / EgoVerse 的差异

| | EgoDex | EgoVerse | WorldEngine |
|---|---|---|---|
| 原始格式 | HDF5（SE3 4×4） | zarr（kpts+wrist quat） | **mcap（protobuf, av1 视频）** |
| 关键点 | 25/手 | 21/手 | **21/手（命名 tracker）** |
| 坐标系 | world→camera | SLAM world→device | **pelvis→head_cam（=相机系，已验证）** |
| 旋转 | 矩阵→rot6d | quat(wxyz)→rot6d | **quat(xyzw)→rot6d** |
| 视频 | 现成 mp4（symlink） | zarr JPEG（reencode） | **av1 逐帧 → 导出 h264 mp4** |
| 缺失 | 几乎无 | Aria/MECKA/Scale 各异 | 帧级质量（status/quality/conf）|
| 位置投影校验 | — | 已验证 | **已验证（§5.3，关键点贴合手）** |
| rot6d R_FIX | 基准 | 已对齐 | **未做（仅混训时需要，§2.6）** |

---

## 7. 待迭代清单

1. **rot6d 约定**：位置已通过投影确认（§5.3）；仅在与 EgoDex/EgoVerse 混训时需推导并加 R_FIX（§2.6）。
2. **视频源**：headcam（前向）vs down（朝下）——按训练目标定，影响 §2 的相机系语义。
3. **task 文本**：当前 mcap 无任务标注，默认 fallback 文本；若全量数据带标注，在 index 脚本里补
   `task_text` 富化。
4. **分辨率**：headcam 是 1920×1080（较大），如训练需要可在 export 时加缩放（`ffmpeg -vf scale`）。
5. **全量规模**：export（h264 重编码 1080p）是 CPU 瓶颈，用 `--num_workers` + 多节点 `--shard_idx`。
