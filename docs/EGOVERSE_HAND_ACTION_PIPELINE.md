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

| 偏移 | 维度 | 内容 | 来源 (MECKA/Scale/EgoDex) | 来源 (Aria) |
|------|------|------|------|------|
| 0–2 | 3 | 左手腕 3D 位置 | `left.obs_wrist_pose[:3]` | 同左 |
| 3–8 | 6 | 左手腕 6D 连续旋转 | `left.obs_wrist_pose[3:7]` (quat→rot6d) | 同左 |
| 9–11 | 3 | 左拇指指尖 3D | `left.obs_keypoints` landmark **4** | landmark **0** |
| 12–14 | 3 | 左食指指尖 3D | `left.obs_keypoints` landmark **8** | landmark **1** |
| 15–17 | 3 | 左中指指尖 3D | `left.obs_keypoints` landmark **12** | landmark **2** |
| 18–20 | 3 | 左无名指指尖 3D | `left.obs_keypoints` landmark **16** | landmark **3** |
| 21–23 | 3 | 左小指指尖 3D | `left.obs_keypoints` landmark **20** | landmark **4** |
| 24–26 | 3 | 右手腕 3D 位置 | `right.obs_wrist_pose[:3]` | 同左 |
| 27–32 | 6 | 右手腕 6D 连续旋转 | `right.obs_wrist_pose[3:7]` (quat→rot6d) | 同左 |
| 33–35 | 3 | 右拇指指尖 3D | `right.obs_keypoints` landmark **4** | landmark **0** |
| 36–38 | 3 | 右食指指尖 3D | `right.obs_keypoints` landmark **8** | landmark **1** |
| 39–41 | 3 | 右中指指尖 3D | `right.obs_keypoints` landmark **12** | landmark **2** |
| 42–44 | 3 | 右无名指指尖 3D | `right.obs_keypoints` landmark **16** | landmark **3** |
| 45–47 | 3 | 右小指指尖 3D | `right.obs_keypoints` landmark **20** | landmark **4** |

> **注意**：MECKA/Scale/EgoDex 使用 MediaPipe 21-keypoint 顺序，而 **Project Aria 使用完全不同的顺序**
> （[0-4]=五指指尖, [5]=wrist, [6-19]=各指关节, [20]=palm_center）。
> 提取脚本会根据 embodiment 自动选择正确的 fingertip 索引。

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

### 2.3 缺失帧与零填充处理（四个数据源详解）

EgoVerse 的三种 embodiment 以及 EgoDex 各自有不同的缺失帧处理机制。
我们的提取脚本需要正确处理这些差异，确保最终输出的零填充都在 **camera/head frame** 下。

---

#### 2.3.1 EgoDex（Apple Vision Pro / ARKit）

**原始数据**：HDF5 文件，每个关节一个 `(N, 4, 4)` SE(3) 矩阵，全部在 ARKit 世界坐标系下。

- **不存在缺失帧**：ARKit 对每个录制帧都输出有效的变换矩阵。即使置信度低（可通过可选的
  `confidences/` 组判断），变换矩阵本身仍然是有效值（可能是插值结果）。
- **我们的处理**：直接做 world→camera 变换。唯一的防御机制是检查关节 key 是否存在于 HDF5 中
  （如某个 HDF5 文件缺少 `leftThumbTip` key），缺失 key 的关节直接输出零——这些零**在 camera frame 下**。
- **零填充坐标系**：**camera frame**（直接输出零，不经过坐标变换）。

#### 2.3.2 MECKA

**zarr 写入流程**（`mecka_to_zarr.py`）：

1. 预分配 `np.zeros((num_frames, ...))` 用于 keypoints(63D) 和 wrist_pose(7D)
2. 逐帧逐手：如果 CSV 中该帧该手有**完整的 21 个 landmarks** → 计算并写入；
   否则 → 整手保持预分配的零（**全有或全无**，不存在部分 keypoint 缺失）
3. 零值在 **SLAM 世界坐标系** 下，即 `[0,0,0]` 代表世界原点

**缺失一致性**：当 keypoints 全零时，wrist_pose 也一定全零（`[0,0,0,0,0,0,0]`），两者完全同步。

**我们的处理**：在 `_extract_one_hand` 中检测 `obs_keypoints`（63D）是否全零：
- 全零 → 该帧该手直接输出 24D 零（**head frame**），跳过坐标变换
- 非零 → 正常做 world→head 变换

**为什么需要此修复**：世界系下的 `[0,0,0]` 经过 `p_head = R_w2h @ [0,0,0] + t_w2h = t_w2h` 变换后，
变成头部到世界原点的偏移（约 ~1m 量级，因 MECKA 世界原点离交互区较近），产生错误的非零值。

#### 2.3.3 Aria

**VRS 提取流程**（`aria_utils.py AriaVRSExtractor`）：

1. 每个 RGB 时间戳查询最近的手部追踪结果
2. 如果手被检测到（confidence ≥ 0 且 `world_device_T` 可用）→ 填入真实的 keypoints 和 wrist_pose（世界系）
3. 如果手**未检测到** → 该帧数据保持初始值 `np.full(..., 1e9)`（哨兵值）
4. **`clean_data`**：在写入 zarr 前，检测任一维度 `≥ 1e8` → **整帧丢弃**（连图像、时间戳一起同步删除）

**zarr 写入**（`ZarrWriter`）：`total_frames` = clean_data 后的真实帧数。
数组按 `chunk_timesteps=100` 向上取整，不足部分用 `np.zeros` **末尾填充**。

**我们的处理**：读取 `num_frames = total_frames` 只处理 `[:num_frames]`，末尾零填充自动跳过。
有效帧范围内所有帧都有真实数据，**不需要任何零检测**。

**零填充坐标系**：**不存在零填充问题**。唯一的零是 zarr 数组末尾的 chunk 对齐填充，被 `total_frames` 截断。

#### 2.3.4 Scale

**SFS 数据提取流程**（`sfs_data.py`）：

1. `get_hand_keypoints_at_timestamp`：
   - 如果该时间戳该手完全无检测数据，或检测到的 keypoint 数量 < 10 → `result.left = None`（整手缺失）
   - 如果 ≥ 10 个 keypoint → 创建 `np.full((21, 3), INVALID_VALUE=1e9)` 数组，
     填入检测到的 keypoint，**未检测到的个别 keypoint 保持 `1e9`**（理论上可能部分缺失）
2. **实际数据验证**（50 个 episode / 89,702 帧抽样）：**部分 keypoint 缺失率为 0.000%**。
   手要么 21 个 keypoint 全部检测到，要么整手缺失。

**zarr 写入流程**（`sfs_to_egoverse_zarr.py`）：

1. 预分配 `np.full((n_frames, 63), INVALID_VALUE)` 用于 keypoints
2. 逐帧：如果 `hand_keypoints.left is not None` → 写入；否则 → 保持 `1e9`
3. 写入 zarr 前：`np.where(arr >= 1e9 - 1, 0.0, arr)` 逐元素替换
4. **keypoints**：`1e9` → `0.0`（可靠）
5. **wrist_pose 的陷阱**：euler `(1e9, 1e9, 1e9)` 先被 `batch_pose6_to_pose7` 转成四元数（值在 [-1, 1]），
   **逃过** `>=1e9-1` 检测 → 最终 wrist_pose = `[0, 0, 0, 垃圾qw, 垃圾qx, 垃圾qy, 垃圾qz]`

**我们的处理**：与 MECKA 相同——检测 `obs_keypoints`（63D）全零作为整手缺失信号。
选择 keypoints 而非 wrist_pose 作为检测信号，正是因为 Scale 的 wrist_pose 四元数不可靠。

**零填充坐标系**：修复后在 **head frame**。修复前世界系下的零经过变换产生 ~9m 的巨大错误值
（Scale 的 SLAM 世界原点距交互区约 9m，远大于 MECKA）。

---

#### 零填充总览

| 数据源 | 缺失帧机制 | zarr/HDF5 中的表现 | 我们的检测方式 | 最终零填充坐标系 |
|---|---|---|---|---|
| **EgoDex** | 不存在缺失帧 | 所有帧有效 | key 存在性检查（防御） | camera frame |
| **MECKA** | 预分配零（全有或全无） | kp+wp 同步全零 | `obs_keypoints` 63D 全零 | head frame |
| **Aria** | `clean_data` 删除整帧 | 有效范围内无零帧 | 无需检测（`total_frames` 截断） | N/A |
| **Scale** | `1e9` → `0.0` 替换 | kp 全零，wp 四元数垃圾 | `obs_keypoints` 63D 全零 | head frame |

#### 缺失帧输出的 24D 内容详解

检测到缺失帧后，**输出的 24D 向量具体哪些维度为零？** 取决于各数据源的代码路径：

| 数据源 | 缺失帧时 24D 输出 | 代码原理 |
|---|---|---|
| **Scale** | **全部 24D 为零**（pos=0, rot6d=0, fingertips=0） | `_extract_one_hand` 中 `result` 初始化为 `np.zeros((N, 24))`，仅对 `valid_idx`（keypoints 非全零的帧）赋值，缺失帧保持全零。即使 zarr 中 `wrist_pose` 的四元数为垃圾值（euler `1e9` 转换产物），也不会被读取——因为缺失帧整体跳过，不单独处理 wrist_pose 或 keypoints。 |
| **MECKA** | **全部 24D 为零**（与 Scale 走同一代码路径） | 且 MECKA 的 zarr 中 keypoints 全零时 wrist_pose 也一定全零（`[0,0,0,0,0,0,0]`），两者完全同步，所以即使 fallback 到 wrist_pose 检测也是安全的。 |
| **Aria** | **不存在缺失帧**，无零填充输出 | `clean_data` 在写 zarr 前已删除缺失帧（连图像、时间戳一起同步删除），提取时 `[:total_frames]` 截断后每帧都有真实数据。 |
| **EgoDex** | 视 key 缺失粒度而定：**整手 key 缺失 → 24D 全零**；**个别指尖 key 缺失 → 仅该指尖 3D 为零**，手腕 pos(3D)+rot6d(6D) 仍有真实值 | `extract_hand_action_from_hdf5` 按 HDF5 key 逐关节处理：`leftHand` key 不存在则整手 24D 补零；存在时逐指尖检查 key（如 `leftThumbTip`），缺失的指尖单独补零。**注意**：ARKit 实际上不存在帧级或 key 级缺失（每帧每关节都输出有效变换矩阵），此检查纯属防御性代码。 |

> **关键区别**：Scale/MECKA 的零检测在**帧级别**（逐帧判断该手是否缺失），而 EgoDex 的零检测在**关节 key 级别**（整个录制是否缺少某个关节）。Aria 完全不需要零检测。

---

#### 异常帧的处理（position outlier filtering）

除了上述**缺失帧**（world frame 下 keypoints 全零），Scale 数据中还存在第二类坏帧——**异常帧**：keypoints **非零**但值物理上不可能（世界坐标距头部数百米），属于手部追踪器的跟踪错误。这类帧不会被全零检测捕获。

##### 各数据源异常帧情况

| 数据源 | 是否存在异常帧 | 验证方式 |
|---|---|---|
| **MECKA** | **无** | 全量扫描 360p stats.json，position 全局 max=1.19m，远低于阈值 |
| **Aria** | **无** | 全量扫描 480p 全部 2420 个 episode / 1124 万帧，零异常帧 |
| **Scale** | **有** | 全量扫描 480p 全部 17090 个 episode / 2339 万帧，发现 210 个 episode 共 6110 帧异常（左手 1784 帧 + 右手 4326 帧，占比 0.026%） |
| **EgoDex** | **无** | ARKit 输出稳定，不存在此类追踪错误 |

##### 检测与处理逻辑

在 head frame 下，对**每只手**独立检查 position 维度（wrist_pos 3D + fingertips 15D = 18D）：

```
left_pos_dims  = [0:3] + [9:24]    # 18D
right_pos_dims = [24:27] + [33:48] # 18D
```

如果某帧某手满足以下两个条件，则判定为异常帧：
1. position 维度**不全为零**（排除已被缺失帧检测处理的帧）
2. `max(abs(position_dims)) > threshold`（默认 threshold = **2.0m**）

异常帧该手的**整个 24D 设为零**（pos + rot6d + fingertips 全部清零）。两只手独立判断，互不影响。

> **为什么只检测 position 不检测 rot6d？**
> rot6d 经过 Gram-Schmidt 正交化（`rot6d_to_matrix`）后会被强制归一化到 [-1, 1]，即使原始四元数是垃圾值，
> 正交化后的 rot6d 也"看起来正常"。因此无法通过 rot6d 本身检测异常。但这不影响正确性——
> position 异常的帧整手 24D 全部清零，包括 rot6d。

> **阈值 2.0m 的安全性**：MECKA 全局 max position = 1.19m，Aria 全量扫描无超过 2.0m 的帧。
> 该阈值仅影响 Scale 中真正的追踪错误帧，不会误伤正常数据。

##### 代码位置

- **提取时检测**（新版 extract 脚本）：`_extract_one_hand()` 末尾，参数 `outlier_threshold=2.0`
- **后处理修复**（旧版提取数据）：`fix_egoverse_position_outliers.py`，与 extract 逻辑等价

##### 与 fix 步骤的关系

| fix 脚本 | 修改维度 | 是否影响异常帧检测 |
|---|---|---|
| `fix_rot6d` | `[3:9]`, `[27:33]`（rot6d） | **不影响**——position 维度不变 |
| `fix_aria_fingertip` | `[9:24]`, `[33:48]`（fingertips） | **不影响**——重提取的是 zarr 合法数据，不会引入新异常 |

因此 `fix_egoverse_position_outliers.py` 可在 fix_rot6d / fix_fingertip 的**前后任意时刻**运行，
等价关系成立：**旧 extract + fix_position_outliers ≡ 新 extract（带 threshold）**。

### 2.4 四元数到 6-D 旋转的转换

EgoVerse 的 `obs_wrist_pose` 格式为 `(x, y, z, qw, qx, qy, qz)`，其中四元数按 `(qw, qx, qy, qz)` 顺序（wxyz，EgoVerse/Aria 标准约定）。

**坐标变换**：EgoVerse zarr 中所有 pose 和 keypoint 存储在 **SLAM 世界坐标系**（`CONTRIBUTING_DATA.md` §6.1）。提取时使用每帧的 `obs_head_pose`（也是 `xyz + quat(wxyz)`）计算 world-to-head 变换，将所有数据转到 **头部/设备坐标系**（+X 右、+Y 下、+Z 前）：
1. 从 `obs_head_pose` 计算 R_w2h = R_h2w^T，t_w2h = -R_w2h · t_h2w
2. 位置变换：p_head = R_w2h · p_world + t_w2h
3. 旋转变换：R_head = R_w2h · R_world → 取前两列得 6-D 连续表示

这与 EgoDex 使用 `transforms/camera` 做 world-to-camera 变换的逻辑完全对应。

### 2.5 手腕 rot6d 约定对齐（与 EgoDex 统一）

不同 embodiment 的 zarr 数据使用不同的手腕局部坐标系定义。`extract_egoverse_hand_actions.py`（Step 2）仅完成 world→camera 的坐标系变换，**不** 做任何 rot6d 约定修正。修正在后续的 embodiment-specific 脚本中完成（见 Step 3.5）。

**EgoDex (ARKit) 目标约定**（以右手为例）：
| 轴 | 方向 | 含义 |
|---|---|---|
| col0 (X/红) | 近端（指向前臂/身体） | proximal |
| col1 (Y/绿) | 掌背方向（垂直于手掌向背面） | dorsum |
| col2 (Z/蓝) | 桡侧（指向拇指方向） | radial |

左手的三个轴方向与右手完全相反（解剖学对称），与 EgoDex 的左手行为一致：col0=distal, col1=palm, col2=ulnar。

#### MECKA 原始约定与修正

MECKA (`compute_hand_pose_xyzquat`) 右手局部帧：[ulnar, dorsum-mix, distal]

```python
R_FIX_RIGHT = [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]  # det = +1
R_FIX_LEFT  = [[0, 0, -1], [0,  1,  0], [ 1,  0,  0]]  # det = +1
```

#### Aria 原始约定与修正

Aria (`transform_device_wrist` + `T_ROT_CAM`) 三种子类型（bimanual, left_arm, right_arm）手腕定义一致：

| 手 | col0 (红) | col1 (绿) | col2 (蓝) |
|---|---|---|---|
| 右手 | dorsum (掌背) | radial (桡侧/拇指方向) | proximal (近端/前臂) |
| 左手 | dorsum (掌背) | radial (桡侧/拇指方向) | distal (远端) |

```python
R_FIX_RIGHT_ARIA = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]  # det = +1
R_FIX_LEFT_ARIA  = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]  # det = +1
```

#### Scale 原始约定与修正

Scale (`_compute_hand_orientation` + `flip_x`)：

| 手 | col0 (红) | col1 (绿) | col2 (蓝) |
|---|---|---|---|
| 右手 | ulnar (尺侧/小指方向) | palm (手心) | distal (远端) |
| 左手 | radial (桡侧/拇指方向) | palm (手心) | distal (远端) |

```python
R_FIX_RIGHT_SCALE = [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]  # det = +1, 与 MECKA 相同
R_FIX_LEFT_SCALE  = [[0, 0, -1], [0,  1,  0], [ 1,  0,  0]]  # det = +1, 与 MECKA 相同
```

> Scale 的修正矩阵恰好与 MECKA 完全一致。

#### 缺失整只手时 rot6d 全零与 fix 脚本行为

Step 2 若判定某手 **missing**（如 MECKA/Scale：`obs_keypoints` 63D 全零），该手输出的 **整条 24D 均为零**，其中包括手腕 rot6d（左手 `[3:9]`，右手 `[27:33]`）。Aria 的 `aria_left_arm` / `aria_right_arm` 在数据中不存在的一侧同样在 parquet 里保持 **整侧 24D 为零**。

后续的 rot6d→矩阵→Gram-Schmidt→再编码 rot6d 若直接作用于 **全零 6D**，会对零向量归一化产生 **0/0 → NaN**，污染 parquet 与 GEAR `stats.json`。因此 **MECKA 与 Aria/Scale 两条 rot6d fix 脚本采用同一策略**：

| 脚本 | 适用数据 | 全零 rot6d（‖rot6d‖₂ ≤ 1e⁻⁶） |
|---|---|---|
| `fix_mecka_rot6d_convention.py` | 360p **MECKA_BIMANUAL** | **不修正**：该行 rot6d **保持全零** |
| `fix_egoverse_480_rot6d_convention.py` | 480p **Aria（三种）/ Scale** | **同上**（脚本内 `fix_rot6d`：`norms > 1e-6` 才应用 `R @ R_fix`） |

**实务**：MECKA 双眼数据中「单手 whole-hand missing」帧在入选 episode 里很少见；480p 上 **单手 episode** 中未使用的一侧整条为零，依赖上述跳过逻辑才安全。**两类脚本现已对齐**，行为一致。

### 2.6 Keypoint 排列顺序

`obs_keypoints` 为 (63,) = 21 个 3D keypoint，遵循标准 MANO / Project Aria 顺序：
- 0: 手腕
- 1–4: 拇指 (CMC → MCP → IP → **tip**)
- 5–8: 食指 (MCP → PIP → DIP → **tip**)
- 9–12: 中指 (MCP → PIP → DIP → **tip**)
- 13–16: 无名指 (MCP → PIP → DIP → **tip**)
- 17–20: 小指 (MCP → PIP → DIP → **tip**)

提取时只取 5 个指尖 (indices 4, 8, 12, 16, 20)。

### 2.7 全量诊断扫描结果（extract 阶段数据质量验证）

为验证 Step 2 extract 输出在 fix_rot6d **之前**的数据质量，使用 `extract_egoverse_hand_actions.py --diag_only` 对全部 61,120 个 episode（MECKA 41,610 + Scale 17,090 + Aria 2,420）进行了帧级扫描，检查两类问题：

#### 2.7.1 缺失帧与零填充 rot6d 统计

| Embodiment | episodes | 左手 missing 帧 | 右手 missing 帧 | 左手 outlier 清零帧 | 右手 outlier 清零帧 |
|---|---|---|---|---|---|
| **MECKA_BIMANUAL** | 41,610 | 0 | 0 | 0 | 0 |
| **scale** | 17,090 | 1,106,571 | 12,028 | 1,784 | 4,326 |
| **aria** | 2,420 | 0 | 0 | 0 | 0 |

说明：

- **missing**：上游 zarr 中 `obs_keypoints` 63D 全零的帧，extract 输出该手 24D 保持全零。
- **outlier 清零**：非 missing 但 head frame 下 position 维度 `max(|pos|) > 2.0m` 的帧，整手 24D 被清零。
- **intersect（missing ∩ rot6d 全零）**：对所有 embodiment，此值与 missing 完全一致——即每个 missing 帧的 rot6d 确实为全零，extract 逻辑正确。

**关键结论**：

1. **MECKA 没有任何缺失帧**。之前担心的「MECKA 缺失手帧 → rot6d 全零 → fix_rot6d 做 Gram-Schmidt 产生 NaN」在逻辑上成立，但**实际数据中不会触发**。fix 脚本中 `‖rot6d‖≤1e⁻⁶` 的跳过保护是纯粹的防御性编程。
2. **Aria 也完全干净**——`clean_data` 阶段已在写 zarr 前删除了所有缺失帧。
3. **Scale 有大量缺失帧**（左手约 110 万帧，右手约 1.2 万帧）。左手缺失远多于右手，符合「单手操作时另一只手不在视野」的场景。另有约 6,000 帧被 outlier 阈值保护性清零。这些帧在后续 fix_rot6d 中会被 `‖rot6d‖≤1e⁻⁶` 跳过逻辑安全处理。

#### 2.7.2 rot6d 维度越界检查（|dim| > 1 + 1e⁻⁵）

**背景与动机**：rot6d 是旋转矩阵的前两列，每个分量的绝对值理论上不应超过 1。如果 extract 阶段就存在 `|rot6d_dim| > 1` 的异常值，后续 fix_rot6d 的 Gram-Schmidt 正交化会将其归一化回 `[-1, 1]`，从而**掩盖**问题——最终 GEAR stats 的 min/max 看起来正常，但源头数据实际有误。因此需要在 fix **之前**检查 extract 原始输出。

**扫描结果**：

| Embodiment | 左手 rot6d oob 帧数 | 右手 rot6d oob 帧数 |
|---|---|---|
| **MECKA_BIMANUAL** | 0 | 0 |
| **scale** | 0 | 0 |
| **aria** | 0 | 0 |

**所有 embodiment 的 rot6d 维度绝对值均未超过 1 + 1e⁻⁵**。

**结论**：extract 输出的 rot6d 本身就是合法的旋转矩阵分量，不存在「fix_rot6d 掩盖了源头异常」的情况。这与预期一致：rot6d 来自 `rotmat_to_rot6d(R)`，只要上游四元数是单位四元数（`quat_wxyz_to_rotmat` 保证），旋转矩阵每个元素天然满足 `|val| ≤ 1`。

#### 2.7.3 综合质量总结

| 检查项 | MECKA | Scale | Aria |
|---|---|---|---|
| 缺失帧（missing） | 无 | 左手 ~110 万帧、右手 ~1.2 万帧 | 无 |
| 位置 outlier 清零 | 无 | 左 1,784 帧、右 4,326 帧 | 无 |
| rot6d 越界（fix 前） | 无 | 无 | 无 |
| NaN 风险（fix 后） | 无 | 无（缺失帧 rot6d 被跳过） | 无 |

> **诊断脚本用法**：`extract_egoverse_hand_actions.py` 支持 `--diag_only`（只扫 zarr 做诊断、不写 parquet），并行时各 shard 自动写入 `shard_*.extract_diag.json`，跑完后用 `--merge_diag_json_only` 合并全部 shard 的统计。详见脚本 `--help`。

---

## 3. 脚本总览

- `scripts/data/index_egoverse_zarr_dataset.py` — 扫描 EgoVerse zarr 结构，读取 `annotations` zarr 数组富化 task 描述（**共用，无需重跑**）
- `scripts/data/extract_egoverse_hand_actions.py` — 提取 48-D 手部动作（仅做 world→camera 变换，**不**做 rot6d 约定修正）
- `scripts/data/convert_30hz_manifest_to_lerobot.py` — 转 LeRobot 训练集（**共用**）
- `scripts/data/convert_lerobot_to_gear.py` — 生成 GEAR 元数据（**共用**）
- `scripts/data/fix_mecka_rot6d_convention.py` — 修正 MECKA 手腕 rot6d 约定（**仅 360p MECKA**；对 ‖rot6d‖≤1e⁻⁶ 的行跳过修正，与 480 脚本一致）
- `scripts/data/fix_egoverse_480_rot6d_convention.py` — 修正 Aria/Scale 手腕 rot6d 约定（**仅 480p**，自动区分 embodiment；全零 rot6d 行跳过修正）
- `scripts/data/fix_aria_fingertip_indices.py` — 修正 Aria fingertip 关键点索引（**仅 480p Aria**，需访问原始 zarr）
- `scripts/data/fix_egoverse_position_outliers.py` — 清除 Scale 异常帧（**仅 480p**，position outlier → 24D 清零）
- `scripts/train/pretrain_hand.sh` — 预训练入口

> **最短路径**：Step 1 → Step 2 → Step 2.5 → Step 3 (×2) → Step 3.5 (fix fingertip + fix rot6d + fix outliers) → Step 4 (GEAR) → Step 5

---

## 4. 端到端步骤

### Step 1: 扫描 EgoVerse zarr 并生成索引（已有可跳过）

除了读取 `zarr.json` 的 `task_description` / `task_name` / `task` 属性外，脚本还会尝试解码每个 episode 的 `annotations` zarr 数组（zarr v3 sharding_indexed 格式，vlen-bytes + zstd 压缩），读取其中的逐步动作标注文本。

**`task_text` 富化逻辑**：仅对 **Scale** embodiment，当 `annotations` 数组包含有效数据时，自动将标注文本拼接到描述后（`_ANNOTATION_ENRICH_EMBODIMENTS = {"scale"}`）。其他 embodiment 无论 annotations 是否存在，均保持原始描述不变：

| Embodiment | 原始 `task_description` | `annotations` | 富化后的 `task_text` |
|---|---|---|---|
| **Scale** | 短标签（如 "Sort utensils"） | 有逐步标注（17,086/17,090 有数据） | `"Sort utensils: Open the cutlery drawer; Retrieve the spoon..."` |
| **MECKA** | VLM 描述（长短不一） | 有标注但不拼接 | 保持原描述不变 |
| **Aria** | 短标签（如 "folding clothes"） | 空（shape=[0]） | 保持原短标签不变 |

index 记录中新增两个字段：`annotation_summary`（拼接后的标注文本）和 `num_annotations`（标注条数）。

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

### Step 2.5: 按 embodiment 分割 index（区分 360p / 480p）+ 清理脏数据

MECKA_BIMANUAL 的视频分辨率为 640×360，其余人手 embodiment（aria_*、scale）为 640×480。训练时需要分开处理，因此在转 LeRobot 之前先将 index 按 embodiment 拆分为两个文件。

同时过滤掉不应进入训练的脏 episode：

| 被过滤的 task | 涉及 embodiment | 数量 | 说明 |
|---|---|---|---|
| `"debug"` | MECKA_BIMANUAL | ~7,014 | 采集系统调试录制，平均仅 174 帧 |
| `"N/A"` | aria_bimanual | 2 | 缺少任务标注 |
| `"test"` | aria_bimanual / eva | 1+1 | 测试录制 |
| `"nan"` | scale | 10 | 缺失值（Python NaN 转字符串） |

```bash
python3 -c "
import json

DIRTY_TASKS = {'debug', 'test', 'n/a', 'na', 'nan', '', 'none', 'null'}

f360 = open('data/egoverse/index/egoverse_index_360.jsonl', 'w')
f480 = open('data/egoverse/index/egoverse_index_480.jsonl', 'w')
n360 = n480 = n_dirty = 0
for line in open('data/egoverse/index/egoverse_index.jsonl'):
    rec = json.loads(line)
    if rec.get('error'): continue
    task = rec.get('task_text', '').strip().lower()
    if task in DIRTY_TASKS:
        n_dirty += 1; continue
    emb = rec.get('embodiment', '')
    if emb == 'MECKA_BIMANUAL':
        f360.write(line); n360 += 1
    elif emb in ('aria_bimanual', 'aria_left_arm', 'aria_right_arm', 'scale'):
        f480.write(line); n480 += 1
f360.close(); f480.close()
print(f'Done. 360p: {n360}, 480p: {n480}, filtered dirty: {n_dirty}')
"
```

产出：
- `data/egoverse/index/egoverse_index_360.jsonl`（MECKA_BIMANUAL，~34.6K episode，已排除 debug）
- `data/egoverse/index/egoverse_index_480.jsonl`（aria + scale，~19.5K episode，已排除 N/A、test）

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

### Step 3.5a: 修正 Aria fingertip 关键点索引（仅旧版提取数据需要）

Project Aria 的手部追踪使用与 MediaPipe 完全不同的 21-keypoint 排列：

| 索引 | Aria | MediaPipe |
|------|------|-----------|
| 0 | thumb_fingertip | wrist |
| 1 | index_fingertip | thumb_cmc |
| 2 | middle_fingertip | thumb_mcp |
| 3 | ring_fingertip | thumb_ip |
| 4 | pinky_fingertip | thumb_tip |
| 5 | **wrist** | index_mcp |
| ... | ... | ... |
| 20 | palm_center | pinky_tip |

提取脚本（`extract_egoverse_hand_actions.py`）已修正为按 embodiment 自动选择正确索引，**用当前版本从头提取则无需进行此步**。
仅对旧版提取脚本生成的 480p 数据，需要运行 post-hoc 修复脚本（从原始 zarr 重新读取正确 fingertip）：

```bash
python scripts/data/fix_aria_fingertip_indices.py \
  --data_root data/egoverse_hand_pretrain_lerobot_480 \
  --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
  --manifest_dir data/egoverse/manifests/hand_action_shards \
  --num_workers 16
```

预览模式：

```bash
python scripts/data/fix_aria_fingertip_indices.py \
  --data_root data/egoverse_hand_pretrain_lerobot_480 \
  --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
  --manifest_dir data/egoverse/manifests/hand_action_shards \
  --dry_run
```

> 此脚本仅修改 action 的 fingertip 列（[9:24] 和 [33:48]），不影响手腕位置/旋转。
> 与 rot6d fix 互不干扰，执行顺序无所谓。

### Step 3.5b: 修正手腕 rot6d 约定（按 embodiment 单独执行）

Step 2 提取的 48-D 动作仅完成了 world→camera 坐标系变换，手腕 rot6d 的局部帧约定保留了各 embodiment 原始定义。此步骤按 embodiment 分别应用修正矩阵，将 rot6d 约定对齐到 EgoDex。

> **⚠ 执行时机**：必须在 Step 4（GEAR 转换）**之前**运行，因为 GEAR 会计算 `stats.json`（action 的 mean/std/min/max 等），fix 后数据才能产出正确的统计量。
>
> **全零 rot6d（缺失整只手 / 单手 episode 未用侧）**：MECKA 与 Aria/Scale 两个脚本均 **跳过** ‖rot6d‖≤1e⁻⁶ 的行，保持全零、避免 NaN。详见 **§2.5「缺失整只手时 rot6d 全零与 fix 脚本行为」**。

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

> **⚠ 仅限 MECKA 数据**：`fix_mecka_rot6d_convention.py` 使用的 `R_FIX_RIGHT`/`R_FIX_LEFT` 是专门为 MECKA 推导的，**不适用于** Aria 和 Scale。
> **全零 rot6d**：与 480 脚本一致，缺失手的 rot6d **不作 Gram-Schmidt 修正**，保持为零。

**Aria / Scale（480p）**：

480p 数据集混合了 Aria（bimanual/left_arm/right_arm）和 Scale 两种 embodiment，脚本自动根据 index 映射区分并应用对应的 R_FIX 矩阵。

```bash
python scripts/data/fix_egoverse_480_rot6d_convention.py \
  --data_root data/egoverse_hand_pretrain_lerobot_480 \
  --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
  --manifest_dir data/egoverse/manifests/hand_action_shards \
  --num_workers 16
```

预览模式（只检查不修改文件）：

```bash
python scripts/data/fix_egoverse_480_rot6d_convention.py \
  --data_root data/egoverse_hand_pretrain_lerobot_480 \
  --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
  --manifest_dir data/egoverse/manifests/hand_action_shards \
  --num_workers 16 \
  --dry_run
```

> **Aria**：单手 embodiment（`aria_left_arm` / `aria_right_arm`）未参与追踪的一侧，`action` 中对应半侧 24D（含 rot6d）全为零，`fix_rot6d` **跳过**这些行。
>
> **Scale**：条目多为双手双关键点，`missing` 帧仍为整手 24D 全零；若存在同类帧，同样被跳过。
>
> MECKA、Aria、Scale **三条 embodiment 路径在后处理上的约定一致**：只对「非零 norm」的 rot6d 施加 `R_fix`，详见 §2.5 表格。

### Step 3.5c: 清除 Scale 异常帧（position outlier filtering）

Scale 数据中存在少量追踪错误帧——keypoints 非零但 position 值物理上不可能（距头部数百米）。
此步骤检测并清零这些异常帧。**仅影响 Scale 数据**（Aria 和 MECKA 无异常帧）。

新版 `extract_egoverse_hand_actions.py` 已内置阈值检测（`outlier_threshold=2.0`），
用当前版本从头提取则**无需此步**。仅对旧版提取的数据需要运行后处理：

```bash
python scripts/data/fix_egoverse_position_outliers.py \
  --data_root data/egoverse_hand_pretrain_lerobot_480 \
  --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
  --manifest_dir data/egoverse/manifests/hand_action_shards \
  --threshold 2.0
```

预览模式（只统计不修改）：

```bash
python scripts/data/fix_egoverse_position_outliers.py \
  --data_root data/egoverse_hand_pretrain_lerobot_480 \
  --index_jsonl data/egoverse/index/egoverse_index_480.jsonl \
  --manifest_dir data/egoverse/manifests/hand_action_shards \
  --threshold 2.0 \
  --dry_run
```

> 此脚本自动构建 episode→embodiment 反向索引，输出中按 chunk 和 aria/scale 分别统计异常帧数。
> 可在 fix_fingertip / fix_rot6d 的**前后任意时刻**运行（position 维度与 rot6d/fingertip fix 互不干扰）。
> 等价关系：**旧 extract + fix_position_outliers ≡ 新 extract（带 threshold）**。

### Step 4: 生成 GEAR 元数据

> **⚠ 必须在所有 fix 步骤（Step 3.5a/3.5b/3.5c）完成后再运行**，否则 `stats.json` 中的统计量会基于未修正的数据。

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

#### 5.4.1 各 embodiment 相机内参说明

| Embodiment | 内参类型 | zarr 元数据 | 可视化脚本使用值 |
|---|---|---|---|
| **Aria** | **全局固定** | 不写入 `camera_intrinsics` | `egomimicUtils.py` 固定值 |
| **MECKA** | **全局固定** | 有 per-episode `intrinsics.json`，但各 episode 基本一致 | `egomimicUtils.py` 固定值 |
| **Scale** | **per-episode 变化** | 每条 episode 写入 `camera_intrinsics`（来自 SFS 标定） | zarr 统计均值 |

**Aria 内参来源**：图像 pipeline 使用 `projectaria_tools` 将原始鱼眼图像 undistort 到线性针孔模型（`get_linear_camera_calibration`），输出固定分辨率 640×480。线性化使用硬编码焦距常数 `133.25430222 × (height/240)`，最终得到 **所有 Aria episode 共享的固定内参**：

```
fx = fy = 266.509,  cx = 320.0,  cy = 240.0  (640×480)
```

来源文件：`EgoVerse/egomimic/scripts/aria_process/aria_utils.py` → `undistort_to_linear()`；
训练矩阵：`EgoVerse/egomimic/utils/egomimicUtils.py` → `ARIA_INTRINSICS`。

**MECKA 内参来源**：MECKA 机器人的 RGB 相机有固定标定参数（原始 1920×1080），缩放到 640×360 后得到训练内参：

```
原始:  fx₀=752.471, fy₀=753.002, cx₀=961.825, cy₀=553.246  (1920×1080)
缩放:  fx =250.824, fy =251.001, cx =320.608, cy =184.415  (640×360)
```

来源文件：`EgoVerse/egomimic/utils/egomimicUtils.py` → `MECKA_INTRINSICS`。
zarr 转换脚本会写入 per-episode `intrinsics.json`，但实测各 episode 值基本相同（同一台机器人），训练/可视化均使用上述固定值。

**Scale 内参来源**：Scale 数据来自不同的采集设备（camera rig），每个 task 的 SFS 文件包含各自的相机标定。`sfs_to_egoverse_zarr.py` 从 SFS 读取 `fx, fy, cx, cy`，按原始分辨率→640×480 缩放后写入 zarr `camera_intrinsics`。

⚠ `egomimicUtils.py` 中硬编码的 `SCALE_INTRINSICS`（`fx=214.134, fy=256.968`）仅对应某一组 rig，与很多 episode 实际内参**不匹配**（差 ~23%）。我们从 50 个 Scale episode 的 zarr 元数据统计得到均值，用于可视化：

```
fx = 174.427,  fy = 209.313,  cx = 326.449,  cy = 260.790  (640×480)
```

注意：Scale 各 episode 内参有一定波动（不同 rig），统计均值用于可视化是合理近似，但投影精度不如 Aria/MECKA。

#### 5.4.2 使用方法

脚本 `scripts/data/visualize_egoverse_hand_actions_on_video.py` 内置了上述各 embodiment 的相机内参，通过 `--embodiment` 参数选择：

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
| 零填充 | 无 | Aria 末尾填充（total_frames 截断）+ MECKA/Scale 帧内整手填零（提取时逐帧检测跳过） |

---

## 7. 常见问题

### Q1: eva 类型的 episode 为什么跳过？
eva 是机器人臂的数据（6-DOF 关节+夹爪），没有人手追踪数据，无法提取 48-D 手部姿态。如需使用，应单独设计其 action 格式。

### Q2: 单手 episode 怎么处理？
缺失手的 24 维全部补零。模型训练时可通过 attention mask 或 loss masking 来忽略零值手的损失，但目前默认不做特殊处理。

### Q3: 坐标范围大致是多少？
修复零填充后，各 embodiment 的手部位置坐标范围相近（~[-1, 1]m 量级），因为都已正确变换到头部/设备坐标系。
缺失手帧输出为全零 24D 向量。q99 归一化会自动处理 embodiment 间的细微差异。

### Q4: 与 EgoDex 的 48-D 可以混合训练吗？
可以。两个数据集的 48-D 格式完全一致（wrist pos + rot6d + 5 fingertips），坐标系也都在相机/设备坐标系下。手腕 rot6d 的局部坐标系约定已通过各 embodiment 的 R_FIX 后处理对齐到 EgoDex（MECKA、Aria、Scale 均已完成）。训练时使用不同的 `embodiment_tag` 区分。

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

---

## 9. 上传/下载数据集到 ModelScope

### 上传

使用 `modelscope upload` CLI，将本地 LeRobot 数据集目录上传为仓库中的一个子文件夹。

> **文件数量限制**：`modelscope upload` 默认限制单次上传最多 100,000 个文件（`UPLOAD_MAX_FILE_COUNT`）和单个目录最多 50,000 个文件（`UPLOAD_MAX_FILE_COUNT_IN_DIR`）。LeRobot 数据集的文件数量通常远超此限（如 EgoDex 约 32 万文件），需要通过环境变量提高上限：
>
> ```bash
> export UPLOAD_MAX_FILE_COUNT=1000000
> export UPLOAD_MAX_FILE_COUNT_IN_DIR=1000000
> ```
>
> 这两个变量在 `modelscope/hub/constants.py` 中通过 `os.environ.get()` 读取，设置后对当前 shell 的所有 `modelscope upload` 命令生效。

**360p MECKA_BIMANUAL 上传**：

```bash
modelscope upload Boqian_Li/Psi_Brain_Egoverse_dataset \
  /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data_v2/EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360 \
  EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360 \
  --repo-type dataset \
  --token <YOUR_MODELSCOPE_TOKEN> \
  --max-workers 32 \
  --endpoint modelscope.ai
```

**480p Aria Scale 上传**：

```bash
modelscope upload Boqian_Li/Psi_Brain_Egoverse_dataset \
  /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data_v2/EgoVerse_hand_pretrain_lerobot_aria_scale_480 \
  EgoVerse_hand_pretrain_lerobot_aria_scale_480 \
  --repo-type dataset \
  --token <YOUR_MODELSCOPE_TOKEN> \
  --max-workers 32 \
  --endpoint modelscope.ai
```

参数说明：
- 第一个位置参数：ModelScope 仓库 ID
- 第二个位置参数：本地目录路径
- 第三个位置参数：上传到仓库中的目标子文件夹名
- `--max-workers 32`：32 路并行上传，加快速度

### 下载

使用 `modelscope download` CLI，从仓库中只下载指定子文件夹（不下载仓库根目录的其他内容）。

**下载 360p MECKA_BIMANUAL**：

```bash
modelscope download \
  --dataset Boqian_Li/Psi_Brain_Egoverse_dataset \
  --include 'EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360/**' \
  --local_dir /mnt/beegfs/datasets/gt_wam_data/EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360 \
  --token <YOUR_MODELSCOPE_TOKEN> \
  --endpoint modelscope.ai \
  --max-workers 128
```

**下载 480p Aria Scale**：

```bash
modelscope download \
  --dataset Boqian_Li/Psi_Brain_Egoverse_dataset \
  --include 'EgoVerse_hand_pretrain_lerobot_aria_scale_480/**' \
  --local_dir /mnt/beegfs/datasets/gt_wam_data/EgoVerse_hand_pretrain_lerobot_aria_scale_480 \
  --token <YOUR_MODELSCOPE_TOKEN> \
  --endpoint modelscope.ai \
  --max-workers 128
```

参数说明：
- `--dataset`：ModelScope 数据集仓库 ID
- `--include 'folder/**'`：glob 模式，只匹配指定子文件夹下的所有文件
- `--local_dir`：下载到本地的目标路径（按需修改）
- `--max-workers 128`：128 路并行下载，大幅加快速度（默认 8，下载方向可以开很大）
