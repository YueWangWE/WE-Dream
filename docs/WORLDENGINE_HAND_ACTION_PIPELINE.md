# WorldEngine（Safari "Ara"）真实手部动作（48-D Hand Pose）提取与训练流程

本文档把 WorldEngine 人类示范采集（`*.mcap`）数据集的 **真实手部追踪标注** 提取为
48-D 动作向量（与 EgoDex / EgoVerse 完全一致的格式），并转换为可训练的 LeRobot 数据集。

> 与 Latent Pipeline 的区别：不需要 LAM 模型，直接从 mcap 的 3D 手部关键点 + 重算手腕朝向提取。
>
> ⚠ **当前状态**：基础流程已跑通且投影**逐点 0px 命中厂家自带 2D 标注**（§5.3）。手腕 rot6d
> 与 EgoDex/EgoVerse 的对齐 fix 矩阵**暂缓**（等重算后的可视化结果再定，见 §2.6 与 §7）。
> 等拿到全量数据，只需改各脚本起点的数据路径即可。

---

## 1. 数据格式速览（一条 mcap == 一个 episode）

每个 `*.mcap` 是一段录制 segment，由 `mcap-protobuf-support` 写入，**protobuf + zstd**。
所有主要 topic 在 **30 Hz** 下帧锁定（`log_time` 完全一致），因此按 `log_time` 排序后逐帧对齐。

| topic | schema / 编码 | 含义 |
|---|---|---|
| `/image/camera/down/lview/image` | foxglove.CompressedVideo（**av1**） | **本流程的标准视频** = headcam 去畸变 + crop 后的结果（1280×720） |
| `/image/camera/down/lview/intrinsics` | foxglove.CameraCalibration | **已矫正针孔**（plumb_bob，D=[0,0,0,0,0]） |
| `/image/camera/down/lview/extrinsics` | foxglove.FrameTransform | **逐帧** pelvis→相机位姿（child=`left_down_headcam_1`） |
| `/headcam_original/image` | foxglove.CompressedVideo（av1） | 原始广角第一视角（**有畸变**，1920×1080），本流程不再用于投影 |
| `/hand/tracking/{left,right}` | safari_sdk … Trackers | **21 个命名 3D 手部关键点**（pelvis 系）+ 一个 MANO 手腕四元数 |
| `/scene/optim/result/skeleton/{l,r}hand` | foxglove.SceneUpdate | 与 `/hand/tracking/*` **同一份 21 关节**（以 LINE_LIST 画骨头线段） |
| `/scene/optim/result/wrist-pose/{l,r}hand` | foxglove.PoseInFrame | 优化后手腕位姿（与 `/hand/tracking` 手腕**逐位相同**） |
| `/plot/optim/root/refs/{l,r}hand` | jsonschema | 每手每帧质量，含 `trusted` 等字段 |
| `/plot/confidence` | jsonschema | 每手三角化置信度（left/right ∈ [0,1]） |
| `/session` | safari_sdk Session | 设备/采集元数据（device_type="Ara" 等） |

**关键点命名顺序**（每手 21 个，MediaPipe / MANO；提取时按**名字**取，不靠索引）：

```
0  *_wrist
1-4   *_thumb_{cmc,mcp,ip,tip}
5-8   *_index_{mcp,pip,dip,tip}
9-12  *_middle_{mcp,pip,dip,tip}
13-16 *_ring_{mcp,pip,dip,tip}
17-20 *_pinky_{mcp,pip,dip,tip}
```

### 1.1 数据源选择（已与厂家确认，2026-06）

| 用途 | 选用 | 原因 |
|---|---|---|
| **视频 / 相机** | `down/lview` | 它就是 headcam **去畸变 + crop** 的结果，内参是干净的已矫正针孔（D=0），无需自己套畸变 |
| **相机位姿** | `.../lview/extrinsics`（逐帧） | 用相机**自己的**逐帧外参投影，能逐点 **0px** 复现厂家自带 2D 标注；用 `/scene/head/pose` 会差 ~7px |
| **关键点**（腕 + 5 指尖，3D pelvis） | `/hand/tracking/*` | 数值上与 `/scene/optim/result/skeleton/*` **完全相同**，但命名/顺序干净（21 关节），解析更稳健 |
| **手腕朝向（右手）** | `stored` = `/hand/tracking/right` 里 `right_wrist` 的 `pose.orientation_xyzw` 字段 | 它和 `/scene/optim/result/wrist-pose/rhand` **逐帧 0 差异、bit 级相同**；已在目标约定里（干净），直接用 |
| **手腕朝向（左手）** | `recompute` = 从 `/hand/tracking/left` 的关节位置几何重算 + 固定 fix（§2.6） | stored 左手（同样取自 `left_wrist.orientation_xyzw` ≡ `/scene/optim/result/wrist-pose/lhand`）是坏的 MANO 镜像，故弃用；改从关节重算后右乘 `R_FIX`（`lh_target`）对齐到 EgoDex/EgoVerse 左手约定 |
| **坏帧** | `status`/`is_quality_bad` + `trusted`（§2.5） | 新增厂家的 `/plot/optim/root/refs/{l,r}hand.trusted` 条件 |

> **`skeleton` 与 `/hand/tracking` 的关系**：`skeleton` 是把同一份 21 关节以 46 点的
> `LINE_LIST`（骨头线段，端点重复）来画；`/hand/tracking` 直接给 21 个命名关节。**实测**两个
> sample（6865 帧）、双手、全部 21 关节，两者最大差 **~1e-16 m（浮点机器精度，bit 级相同）**，
> 所以代码读 `/hand/tracking`（命名、稳健）= 读 `skeleton` 的点，零差异。

> **坐标系**：mcap 里所有手部关键点/位姿都在 **pelvis（骨盆）** 系。提取时用 `down/lview` 相机
> 每帧外参把它们变换到 **down/lview 相机系**（pelvis 充当 EgoVerse 文档里的 "world"），与
> EgoDex/EgoVerse 的 48-D 约定对齐。

---

## 2. 动作表示（48-D Hand Pose）

### 2.1 格式定义（与 EgoDex / EgoVerse 完全一致）

每帧一个 48-D 向量，双手在 **down/lview 相机系** 下：

| 偏移 | 维度 | 内容 | 来源 |
|------|------|------|------|
| 0–2 | 3 | 左手腕 3D 位置 | `left_wrist`（pelvis→相机） |
| 3–8 | 6 | 左手腕 6D 连续旋转 | 由 21 关节重算的统一手腕系 → R →（pelvis→相机）→ rot6d |
| 9–11 | 3 | 左拇指指尖 | `left_thumb_tip` |
| 12–14 | 3 | 左食指指尖 | `left_index_tip` |
| 15–17 | 3 | 左中指指尖 | `left_middle_tip` |
| 18–20 | 3 | 左无名指指尖 | `left_ring_tip` |
| 21–23 | 3 | 左小指指尖 | `left_pinky_tip` |
| 24–47 | 24 | 右手（同上结构） | `right_*` |

### 2.2 坐标系转换

每帧从 `/image/camera/down/lview/extrinsics` 读 `T_pc`（相机在 pelvis 系的位姿，
parent=pelvis、child=`left_down_headcam_1`，即 child→parent 的变换）：

1. `R_w2c = R_pc^T`，`t_w2c = -R_w2c · t_pc`（pelvis→相机）
2. 位置：`p_cam = R_w2c · p_pelvis + t_w2c`
3. 旋转：`R_cam = R_w2c · R_wrist_pelvis` → 取前两列得 6-D 表示

> **为什么用相机外参而不是 `/scene/head/pose`？** `down/lview` 相机帧 `left_down_headcam_1`
> 与 `head_cam` 同一光心（`/scene/tf` 里两者平移逐位相同），但相机有**自己的逐帧外参**
> （3600 帧逐帧发布）。实测：用 `lview/extrinsics` 投影 → 与厂家自带 2D 标注 `/image/optim/
> result/kpts/lview/*` **逐点 0.0px** 吻合；用 `/scene/head/pose` 会系统性偏 ~7px。所以变换后的
> 48-D **就在 down/lview 相机系下**（+X 右 / +Y 下 / +Z 前），与 EgoDex camera-frame 约定一致。

### 2.3 6-D 连续旋转表示

采用 Zhou et al. (CVPR 2019)，取旋转矩阵前两列（避免四元数/欧拉角不连续）。

### 2.4 四元数约定

foxglove 与 safari_sdk 的 orientation 均为 **(x, y, z, w)**（xyzw）。`quat_xyzw_to_rotmat`
转换（注意与 EgoVerse 的 wxyz 不同）。

### 2.5 缺失帧 / 坏帧处理

逐手、逐帧判定为「缺失」并把该手 **24-D 全部清零**（在相机系下，与 EgoVerse 一致），触发条件：

| 条件 | 来源 | data sample 中的表现 |
|---|---|---|
| 手腕 tracker `status != ACTIVE` | `/hand/tracking/*` | sample 全 ACTIVE |
| 手腕 `metadata.is_quality_bad == True` | 同上 | sample 全 False |
| 缺少重算/指尖所需的命名关键点 | 同上 | sample 全齐 |
| **`trusted == False`** | `/plot/optim/root/refs/{l,r}hand`（**新增**） | ep0 右手有 **17 帧** `trusted=false` 被清零 |
| 三角化置信度 `< --min_confidence` | `/plot/confidence` | 默认阈值 1e-6 仅清掉 conf==0 的帧 |
| 变换后位置 outlier `max(\|pos\|) > --outlier_threshold` | 后处理 | sample 无（手部位置 ~0.5m） |

- **`trusted` 标志**：`/plot/optim/root/refs/{l,r}hand` 每帧是一个 json，含
  `trusted / vis_mask / interp_occ / frame_confidence / joints2d_conf_mean / joints3d_valid /
  joints3d_interp`。当前**只用 `trusted`**（`< 0.5` 视为坏帧、该手清零）。`--no_trusted` 可关闭。
  > 这是厂家给的、目前仍在沟通中的判据；之后可能改用更多字段（已留好结构，加字段即可）。
- 全部 topic 帧锁定且数量一致（视频帧数 == 手部消息数 == 外参数），所以 **不存在时间轴级别的
  缺失帧**；缺失只发生在「某帧某手质量差」这一粒度。

### 2.6 手腕朝向：右手 stored / 左手关节重算 + 解剖镜像对齐

mcap 里 stored 的手腕四元数是优化时的 MANO `root_orient`：它**没有**让任一轴指向手根，且
**左手是右手的 MANO 镜像、未对手腕帧做手性修正**，所以左右手腕帧**不共用同一约定**（左手实测
是坏的）。厂家交付（Safari-SDK）的做法是**纯粹从 21 关节位置重算**手腕朝向，对左右手套用**同一套
几何约定**——本流程复现这一做法（`worldengine_mcap_utils.wrist_orientation_R_from_joints`）：

```
z = wrist - middle_mcp        # 指向前臂 / 手根
x = thumb_base - pinky_base   # 对 z 正交化（thumb_base=*_thumb_cmc, pinky_base=*_pinky_mcp）
y = z × x                     # 右手系
```

- 索引：`wrist=*_wrist`、`thumb_base=*_thumb_cmc`、`middle_base=*_middle_mcp`、
  `pinky_base=*_pinky_mcp`（即厂家脚本里的 0 / 1 / 9 / 17）。
- 退化帧（关节 NaN / 共线）回退到 stored 四元数。
- **实现位置**：作为读取阶段的一步插入在 `read_hand_episode` 里（`_resolve_wrist_R`），位置/指尖
  保持不变，只重算手腕朝向；下游 `extract` 直接拿重算好的 `wrist_R_world` 做 pelvis→相机变换。

**stored vs 重算（ep0, 3600 帧，角度差中位数）**：

| 手 | 重算 vs stored | 含义 |
|---|---|---|
| 右手 | **175.5°（常数，p90=中位数）** | stored 右手干净、稳定，**就是我们要的目标约定** |
| 左手 | **93°（散，p90≈107°）** | stored 左手**抖动 / 坏**；重算给出稳定结果 |

> **默认决定**：**右手用 `stored`、左手用 `recompute`**（`--left_wrist_orient recompute
> --right_wrist_orient stored`）。原因：stored 右手四元数本身就在我们最终要转换到的目标约定里
> （干净稳定）；stored 左手是坏的 MANO 镜像，所以左手从关节重算。

#### 手腕轴的目标约定（= EgoDex / EgoVerse，col0/X=红、col1/Y=绿、col2/Z=蓝）

| 轴（颜色） | 右手 | 左手（解剖镜像） | 所在物理轴 |
|---|---|---|---|
| **X = col0（红）** | proximal 近端（指向前臂/身体） | distal 远端（指向指尖） | 手的长轴 |
| **Y = col1（绿）** | dorsum 手背（垂直掌面朝手背） | palm 手心（垂直掌面朝手心） | 掌面法向 |
| **Z = col2（蓝）** | radial 桡侧（指向拇指） | ulnar 尺侧（指向小指） | 手的横轴 |

**左右手的"解剖学对称"具体含义**（与 EgoDex / EgoVerse 完全一致）：

- 三根轴左右手**落在相同的三条物理轴上**（手长轴 / 掌面法向 / 横轴），但**每根轴的指向左右相反**
  ——这就是解剖镜像：
  - X（红）：右手指**近端（朝身体）**、左手指**远端（朝指尖）**；
  - Y（绿）：右手指**手背**、左手指**手心**（"掌面法向"是一根轴、有手背/手心两个相反朝向）；
  - Z（蓝）：右手指**拇指（桡侧）**、左手指**小指（尺侧）**。
- 即你描述的：右手"蓝→拇指、红→朝身体、绿→手背"；左手"蓝→小指、红→远端、绿→手心"。
- 尽管三轴朝向左右镜像，**每只手各自的坐标系仍是合法的右手系（det=+1）**——镜像体现在
  "解剖落点 ↔ 轴" 的对应关系上，不是对某只手的帧做反射。所以左右手都能用同一套 rot6d 表示、
  无需对单只手做镜像矩阵（那会让 det=−1、不合法）。

**当前 WorldEngine 两只手相对该约定的状态**：

- 右手 `stored`：实测**就是**这个约定（数值核验 `dot(X,proximal)=dot(Z,radial)=+1.00`，`dot(Y,dorsum)=+1`）。
- 左手 `recompute`：出来是 `X=拇指(radial) / Y=手背 / Z=朝身体(proximal)`——三根轴**落点对，但指向/排列
  不符合左手目标**，所以右乘一个固定 fix 把它重排/翻号到左手目标约定（见下）。

#### 左手 fix 矩阵（已确定并默认应用）

把当前重算左手映射到目标：`X_tgt=−Z_cur(distal)`、`Y_tgt=−Y_cur(palm)`、`Z_tgt=−X_cur(ulnar)`，
按局部右乘 `R_fixed = R_wrist_cam · R_FIX`：

```
R_FIX = [[ 0,  0, -1],
         [ 0, -1,  0],
         [-1,  0,  0]]      # det=+1，绕 (1,0,-1)/√2 转 180°
```

- 已固化进 `extract`：`--left_wrist_fix lh_target`（默认）、`--right_wrist_fix none`（默认）。
- 已数值验证（左手 fix 后 `dot(X,distal)=dot(Y,palm)=dot(Z,ulnar)=±1.00`，与右手呈解剖镜像）+
  投影可视化复核。
- 可视化脚本里也有同名 preset：`--left_rfix lh_target`（**仅画轴用**，因为数据已带 fix，复核时
  保持默认 `none` 即可，否则会二次叠加）。

---

## 3. 环境与脚本总览

### 3.1 依赖（解析 mcap 需要）

```bash
source /mnt/beegfs/shared/use-miniforge.sh
conda activate /mnt/beegfs/scratch/boqianli/envs/dreamzero
pip install mcap mcap-protobuf-support protobuf
# 系统 ffmpeg 需带 libdav1d（解 av1）+ libx264（重编码）
```

### 3.2 脚本

| 脚本 | 用途 |
|---|---|
| `scripts/data/worldengine_mcap_utils.py` | 共用：mcap 读取 / 四元数 / rot6d / 手部解析 / **手腕朝向重算** |
| `scripts/data/index_worldengine_mcap.py` | 扫描 mcap 目录 → 索引（**共用**，latent 也用） |
| `scripts/data/export_worldengine_videos.py` | mcap av1 → per-episode mp4 + mp4 索引（**共用**） |
| `scripts/data/extract_worldengine_hand_actions.py` | 提取 48-D 手部动作（分片 / resume） |
| `scripts/data/convert_30hz_manifest_to_lerobot.py` | 转 LeRobot（**复用 EgoDex mp4 路径**） |
| `scripts/data/convert_lerobot_to_gear.py` | 生成 GEAR 元数据（**共用**） |
| `scripts/data/visualize_worldengine_hand_actions_on_video.py` | 投影可视化校验（§5.3，区分 OK/缺失/出框） |

> **设计思路**：先把 av1 视频导成 mp4，之后所有下游就和 **EgoDex（`--frame_source mp4`）** 完全一样。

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
  --mp4_root data/worldengine/videos_down_lview \
  --num_workers 0
```

> `--video_topic` 默认即 `down/lview`（`wu.DEFAULT_VIDEO_TOPIC`），`image_{w,h}` 会是 1280×720。

### Step 2: 导出 per-episode MP4（av1 → h264）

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

- mcap 视频是 **逐帧 av1**：脚本把每帧 OBU 拼成 AV1 low-overhead 流，再用 ffmpeg 处理。
- `--codec h264`（默认）：解 av1 后重编码 h264 —— **OpenCV / decord 无法解码 av1**，下游
  convert、训练 loader 都依赖 h264。`--codec copy` 仅当整条链路都能读 av1 时才用。
- **做可视化校验时不要降分辨率**（保持原始 1280×720），否则叠加投影还要换算缩放（脚本能自动按
  视频/内参分辨率缩放，但原分辨率最省心）。
- 多节点：`--shard_idx/--num_shards`，各 shard 写 `*.shardNNNN.jsonl`，跑完拼接。

> **ffmpeg 不在 PATH 时**：脚本自动回退到 `imageio_ffmpeg` 自带静态 ffmpeg（含 `obu` demuxer +
> libdav1d + libx264）；也可 `--ffmpeg /path/to/ffmpeg` 或 `export FFMPEG=...`。

### Step 3: 提取 48-D 手部动作

<!-- Historical resource-allocation detail omitted. -->

```bash
NUM_SHARDS=8
for k in $(seq 0 $((NUM_SHARDS-1))); do
  python scripts/data/extract_worldengine_hand_actions.py \
    --index_jsonl data/worldengine/index/worldengine_index.jsonl \
    --output_dir data/worldengine/manifests/hand_action_shards \
    --video_topic /image/camera/down/lview/image \
    --min_frames 50 \
    --min_confidence 1e-6 \
    --outlier_threshold 2.0 \
    --left_wrist_orient recompute --right_wrist_orient stored \
    --left_wrist_fix lh_target --right_wrist_fix none \
    --shard_idx $k --num_shards $NUM_SHARDS --resume &
done
wait
```

- 输出 `shard_0000.parquet ...`，列 `(episode_uid, src_frame_idx, hand_action[48])`。
- 帧数与顺序和 Step 2 导出的 mp4 **完全一致**（同一 video-topic 时间轴）。
- 手腕朝向开关：`--left_wrist_orient`（默认 `recompute`）、`--right_wrist_orient`（默认 `stored`，§2.6）。
- 手腕 fix 开关：`--left_wrist_fix`（默认 `lh_target`）、`--right_wrist_fix`（默认 `none`，§2.6）。
- 坏帧开关：默认启用 `trusted`；`--no_trusted` 关闭（§2.5）。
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
> `convert_lerobot_to_gear.py` 的 `VALID_EMBODIMENT_TAGS`。训练时还需在
> `dreamzero_cotrain.py` 给该 tag 加 projector / 归一化映射（属训练阶段，超出本文档范围）。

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
"
```

### 5.3 投影可视化

脚本：`scripts/data/visualize_worldengine_hand_actions_on_video.py`。把 48-D 关键点（down/lview
相机系 3D）用**从源 mcap 读到的真实内参**（`/image/camera/down/lview/intrinsics`，通过
`source_episode_uid → mcap_path` 映射）针孔投影回视频帧，并叠加手腕坐标轴。

```bash
python scripts/data/visualize_worldengine_hand_actions_on_video.py \
  --dataset_root data/worldengine_hand_pretrain_lerobot \
  --index_jsonl  data/worldengine/index/worldengine_index_mp4.jsonl \
  --output_dir   data/worldengine_hand_viz \
  --num_episodes 2 --max_frames 300
```

> **投影精度**：`down/lview` 内参是已矫正针孔（D=0），相机系用其逐帧外参，所以**纯针孔投影**即可，
> 实测与厂家自带 2D 标注 `/image/optim/result/kpts/lview/*` **逐点 0.0px** 吻合（§2.2）。
> 已不再使用原始 headcam（广角有畸变，边缘偏 ~70px）。

可选参数：
- `--start_frame N`：从第 N 帧开始渲染（直接跳到缺失/出框段，秒出）。
- `--distortion`：是否套畸变。`down/lview` D=0 → 无影响，**默认关**；仅当指向原始 `/headcam_original`
  时才有意义。
- `--left_rfix / --right_rfix {none,x180,y180,z180,lh_target}`：**仅改可视化的手腕坐标轴朝向**（不改
  关键点/数据），用来肉眼试轴。注意 `extract` 已把 `lh_target` 固化进左手数据，所以复核时这两个
  **保持默认 `none`**（否则二次叠加）。
- 轴颜色：`X=红 Y=绿 Z=蓝（BGR）`，与 EgoDex / EgoVerse 一致。

#### ⚠ 三种手部状态如何可视化

脚本对**每只手、每一帧**分三种状态、**用不同方式画**，绝不静默丢弃：

| 状态 | 触发条件 | 画面表现 |
|---|---|---|
| **正常 OK** | 该手 24-D 非全 0 且手腕投影在画面内 | 绿/蓝 HUD `OK (n/5 tips in frame)`；画手腕点+指尖点+连线+手腕坐标轴 |
| **缺失（全 0 清零）** | 该手整 24-D **精确等于 0**（§2.5）| **灰色** HUD `MISSING (zero-filled)` + 灰色边条；**完全不投影**（绝不画成原点处假手）|
| **跑出视野 OOF** | 被跟踪（非 0）但手腕投影在相机后方（z≤0）或画面外 | **橙色** HUD `OUT OF FOV`；off-image 时画黄色箭头指向被裁剪方向 |

每个 episode 处理完会在 stdout 打印各状态帧数统计，例如 `R states: {'ok': 1915, 'missing': 10}`。

> ℹ `down/lview` 看手清楚但 FOV 比原始 headcam 小、更易 OOF。

---

## 6. 与 EgoDex / EgoVerse 的差异

| | EgoDex | EgoVerse | WorldEngine |
|---|---|---|---|
| 原始格式 | HDF5（SE3 4×4） | zarr（kpts+wrist quat） | **mcap（protobuf, av1 视频）** |
| 关键点 | 25/手 | 21/手 | **21/手（命名 tracker）** |
| 坐标系 | world→camera | SLAM world→device | **pelvis→down/lview 相机系（逐帧外参，已验证 0px）** |
| 手腕朝向 | 矩阵→rot6d | quat(wxyz)→rot6d | **右手 stored / 左手由关节重算 + `lh_target` fix → rot6d（已对齐）** |
| 视频 | 现成 mp4（symlink） | zarr JPEG（reencode） | **av1 逐帧 → 导出 h264 mp4（down/lview 已矫正）** |
| 缺失 | 几乎无 | Aria/MECKA/Scale 各异 | 帧级质量（status/quality/**trusted**/conf）|
| 位置投影校验 | — | 已验证 | **已验证（§5.3，0px 命中厂家标注）** |
| rot6d 对齐 fix | 基准 | 已对齐 | **已对齐：右手 stored 即目标，左手 `lh_target` fix（§2.6）** |

---

## 7. 待迭代清单

1. **手腕 rot6d 对齐**：已完成——右手 stored 即目标约定，左手重算后右乘 `lh_target` fix 对齐
   （§2.6，已数值+可视化验证）。若后续目标约定有变，改 `_RFIX_PRESETS` / `--left_wrist_fix` 即可。
2. **左/右手腕来源**：默认左 `recompute` / 右 `stored`（§2.6）。
3. **坏帧判据**：当前用 `trusted`；厂家仍在沟通，后续可能纳入 `/plot/optim/root/refs/*` 的其他字段。
4. **task 文本**：当前 mcap 无任务标注，默认 fallback 文本；全量数据若带标注，在 index 脚本里富化。
5. **全量规模**：export（h264 重编码）是 CPU 瓶颈，用 `--num_workers` + 多节点 `--shard_idx`。
