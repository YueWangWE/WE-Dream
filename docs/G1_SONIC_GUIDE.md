# G1 Sonic 脚本使用文档

本文档对应 `g1_sonic` embodiment 的端到端流程：

- 将 JSON+JPG 原始数据转换成 DreamZero 可训练格式
- 生成 GEAR 元数据
- 启动训练
- 做离线 open-loop 评估

---

## 1. 数据约定

以 `scripts/data/g1_sonic_mapping.json`（默认）或 `scripts/data/g1_sonic_mapping_neck.json`（含 neck 的变体）为准：

**默认（不含 neck）**

- 视频：仅 `video.head`（来自 `color/` 目录的 JPG 帧）
- 状态（总 43 维）：
  - `state.qpos`: `[0, 29)` — 关节角度
  - `state.hand_joints`: `[29, 43)` — 手部关节
- 动作（总 78 维）：
  - `action.hand_joints`: `[0, 14)` — 目标手部关节
  - `action.token`: `[14, 78)` — tokenized action（量化步长 0.0625）
- **不使用** `states.quat`、`actions.qpos`、顶层 `token`

**含 neck 变体（数据有 `states.neck` / `actions.neck`，例如 `data/throw_trash`）**

通过命令行 `--include-neck`（数据转换）/ `INCLUDE_NECK=1`（多任务转换、训练）切换。embodiment tag 变成 `g1_sonic_neck`。

- 视频：同上
- 状态（总 45 维）：
  - `state.qpos`: `[0, 29)`
  - `state.hand_joints`: `[29, 43)`
  - `state.neck`: `[43, 45)` — 头颈 2 维
- 动作（总 80 维）：
  - `action.hand_joints`: `[0, 14)`
  - `action.neck`: `[14, 16)` — 头颈 2 维
  - `action.token`: `[16, 80)`

原始数据格式：

```
data/pour_water/
├── demonstration_YYYY-MM-DD_HH-MM-SS/
│   ├── episode_0/
│   │   ├── data.json
│   │   └── color/
│   │       ├── frame_000000.jpg
│   │       └── ...
│   └── episode_1/
└── demonstration_.../
```

### 1.1 neck 数据的 sign 约定（SlimeVR / Pico 混采必读）

用 **SlimeVR** 和 **Pico** 两种身体源采集 neck 数据时，`realsense_server.py` 里的
`NECK_YAW_SIGN` / `NECK_PITCH_SIGN` 设的是**相反**的两套：

| 身体源 | `NECK_YAW_SIGN` | `NECK_PITCH_SIGN` |
|---|---|---|
| Pico | `+1` | `-1` |
| SlimeVR | `-1` | `+1` |

这会导致两种源采的 `actions['neck']` 约定相反，**混采前必须先统一**，否则训练时
neck 动作自相矛盾。原因在于录制管线里两个字段来源不同：

- `actions['neck']` ← 端口 5570（publisher 原始输出，**sign 之前**）。所以 sign 配置
  **不影响**它的数值，但 SlimeVR / Pico 的 publisher 坐标系本身相反，导致两源录下来的
  action 在 **yaw 和 pitch 上都反号**。
- `states['neck']` ← 端口 5560（电机 present-position readback，**sign 之后**）。两种源
  都把电机调成「跟着头正确转」，所以 state 的物理朝向**两源本来就一致**。

**判别方法**：同一 episode 内算 `actions['neck']` 与 `states['neck']` 各分量的相关性符号：

| 来源 | `corr(act_yaw, st_yaw)` | `corr(act_pitch, st_pitch)` |
|---|---|---|
| Pico | `+` | `-` |
| SlimeVR | `-` | `+` |

**统一做法（推荐对齐到 Pico 约定）**：

- **SlimeVR 数据**：把 `actions['neck']` 整条向量取负（yaw、pitch **都 ×(−1)**）。
- **Pico 数据**：不动。
- **所有 `states['neck']`**：不动（两源已一致）。
- **推理侧零改动**：部署时 `g1_sonic_client.py` 的 neck action 经端口 5570 进
  `realsense_server.py`，由其固定 sign（保持 Pico 的 `+1/-1`）驱动电机。训练 action 既已
  统一到 Pico 约定，部署时**不要改** `realsense_server.py` 的 sign。

> 注意：是否需要取负**只看实际 sign 配置**，不要只看文件夹名。曾出现过文件夹未带
> `slimevr` 后缀、但数据其实是 SlimeVR 约定的情况（用上面的 corr 判别法复核）。

处理前先备份再原地改 `actions['neck']`，并验证修正后所有数据集统一为
`corr(act_yaw,st_yaw)>0 且 corr(act_pitch,st_pitch)<0`。例如 `data/0628/` 那批就是按
文件夹名含 `slimevr` 分组、对 SlimeVR 组的 `actions['neck']` 取负完成统一的
（备份在 `data/0628/neck_action_backup_slimevr.tar.gz`，已处理目录留有
`.neck_action_negated` 标记防重复执行）。

---

## 2. 脚本清单与职责

### 2.1 `scripts/data/g1_sonic_mapping.json`

定义字段映射、拼接顺序、维度。

### 2.2 `scripts/data/convert_g1_sonic_to_lerobot.py`

将原始 JSON+JPG 转换成 LeRobot 样式目录：

- `data/chunk-xxx/episode_xxxxxx.parquet`
- `videos/chunk-xxx/observation.images.head/episode_xxxxxx.mp4`
- `meta/info.json`
- `meta/g1_sonic_mapping.json`

### 2.3 `scripts/data/convert_lerobot_to_gear.py`

在 `meta/` 下生成 DreamZero 训练所需元数据：

- `modality.json`、`embodiment.json`、`stats.json`
- `relative_stats_dreamzero.json`、`tasks.jsonl`、`episodes.jsonl`

### 2.4 `scripts/train/g1_sonic_training.sh`

启动 G1 Sonic 训练（支持 `SMOKE_TEST=1` 快速冒烟）。同时支持单数据集和多数据集混合训练，见 §4.C.2。

### 2.4.2 `scripts/train/milestone_keeper.sh`

训练无关的独立后台脚本。定期把 `checkpoint-N`（N 为里程碑）硬链接到 `$OUTPUT_DIR/kept/`，避免被 Trainer 的 `save_total_limit` 清理掉。详见 §4.C.3。

### 2.4.1 `scripts/data/g1_sonic_multitask_mapping.json` 和 `scripts/data/convert_g1_sonic_multitask.sh`

多任务批量转换：对 `data/0422/` 这类「一个父目录下每个子目录是一个任务」的布局，按照 JSON 里 `子目录名 -> task 文本` 的映射，依次执行 Step A + Step B，为每个子任务输出一个独立的 LeRobot+GEAR 数据集。

### 2.5 `scripts/open_loop_g1_sonic.py`

离线 open-loop 推理评估，输出 `mse.txt` 和 `all_action_dims.png`。

---

## 3. 环境前提

- 建议使用 `dreamzero` conda 环境
- 可执行 `python`、`torch.distributed`、`opencv-python`、`pandas`、`pyarrow`
- 本地模型目录可用：
  - `./checkpoints/Wan2.1-I2V-14B-480P`
  - `./checkpoints/umt5-xxl`
  - `./checkpoints/DreamZero-AgiBot`

---

## 4. 端到端命令

以下命令默认在仓库根目录执行。

### Step A: JSON+JPG -> LeRobot

```bash
python scripts/data/convert_g1_sonic_to_lerobot.py \
  --input-dir data/throw_trash \
  --output-root data/g1_sonic_lerobot_throw_trash \
  --task-text "pick the white toy and turn left and walk and throw it into the trash can" \
  --fps 30 \
  --train-ratio 1.0 \
  --val-ratio 0.0 \
  --test-ratio 0.0 \
  --overwrite
```

调试小样本可加 `--max-episodes 1`。

数据如果含 `states.neck` / `actions.neck`（如 `data/throw_trash`），加 `--include-neck`：

```bash
python scripts/data/convert_g1_sonic_to_lerobot.py \
  --input-dir data/throw_trash \
  --output-root data/g1_sonic_lerobot_throw_trash \
  --task-text "pick the white toy and turn left and walk and throw it into the trash can" \
  --fps 30 \
  --train-ratio 1.0 --val-ratio 0.0 --test-ratio 0.0 \
  --overwrite \
  --include-neck
```

输出 parquet 中 `observation.state` 是 45 维、`action` 是 80 维；`meta/g1_sonic_mapping.json` 来自 `scripts/data/g1_sonic_mapping_neck.json`。

说明：

- `--task-text "pour water"` 会把所有帧的 `annotation.task` 统一写成该文本。
- 若不指定 `--task-text`，默认使用输入目录名（如 `pour water`）。
- `--train-ratio/--val-ratio/--test-ratio` 会写入 `meta/info.json` 的 `splits`。
- `--include-neck`：state 从 43→45，action 从 78→80；与不带该 flag 的输出**不可混用**于同一次训练。

### Step B: LeRobot -> GEAR 元数据

不含 neck（默认）：

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/g1_sonic_lerobot_throw_trash \
  --embodiment-tag g1_sonic \
  --state-keys '{"qpos":[0,29],"hand_joints":[29,43]}' \
  --action-keys '{"hand_joints":[0,14],"token":[14,78]}' \
  --task-key annotation.task \
  --force true
```

含 neck（搭配 Step A 的 `--include-neck`）：

```bash
python scripts/data/convert_lerobot_to_gear.py \
  --dataset-path data/g1_sonic_lerobot_throw_trash \
  --embodiment-tag g1_sonic_neck \
  --state-keys '{"qpos":[0,29],"hand_joints":[29,43],"neck":[43,45]}' \
  --action-keys '{"hand_joints":[0,14],"neck":[14,16],"token":[16,80]}' \
  --task-key annotation.task \
  --force true
```

### Step B-multi: 多任务批量转换（Step A + Step B 合并）

当原始数据按「父目录/子任务/episode_*/」组织（例如 `data/0422/{pick_place_1,pour_water_1,...}/`），可以用一次命令完成所有子任务的转换。

1. 编辑 `scripts/data/g1_sonic_multitask_mapping.json`，为每个子目录指定 task 文本：

   ```json
   {
     "pick_place_1": "pick up the object and place it",
     "pour_water_1": "pour water into the cup"
   }
   ```

   未列出的子目录会被跳过。

2. 运行 wrapper：

   ```bash
   INPUT_ROOT=./data/0422 \
   OUTPUT_ROOT=./data/g1_sonic_lerobot_0422 \
   MAPPING_JSON=./scripts/data/g1_sonic_multitask_mapping.json \
   bash scripts/data/convert_g1_sonic_multitask.sh
   ```

   可选环境变量：`FPS`、`TRAIN_RATIO/VAL_RATIO/TEST_RATIO`、`MAX_EPISODES`（调试用）、`SKIP_EXISTING=1`（已转换则跳过）、`INCLUDE_NECK=1`（数据含 neck 字段时启用，自动给 Step A 加 `--include-neck`、并把 Step B 的 embodiment-tag/state-keys/action-keys 切到 g1_sonic_neck 版本）。

   输出：

   ```
   data/g1_sonic_lerobot_0422/
   ├── pick_place_1/{data,videos,meta}
   ├── pour_water_1/{data,videos,meta}
   └── ...
   ```

### Step C: 训练

先做 smoke test：

```bash
G1_SONIC_DATA_ROOT=./data/g1_sonic_lerobot \
SMOKE_TEST=1 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/g1_sonic_training.sh
```

如果数据是 neck 变体（Step A/B 用了 `--include-neck` / `INCLUDE_NECK=1`），训练同样设置 `INCLUDE_NECK=1`：

```bash
G1_SONIC_DATA_ROOT=./data/g1_sonic_lerobot_throw_trash \
INCLUDE_NECK=1 \
SMOKE_TEST=1 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/g1_sonic_training.sh
```

`INCLUDE_NECK=1` 会把训练自动切到 `data=dreamzero/g1_sonic_relative_neck`、把默认 `MAX_STATE_DIM` / `MAX_ACTION_DIM` 调成 45/80，并把 mixture_spec 的 embodiment key 由 `g1_sonic` 改成 `g1_sonic_neck`。注意：所有 `G1_SONIC_DATA_ROOT(S)` 指向的数据集 `meta/embodiment.json` 必须是 `g1_sonic_neck`，**不能与不含 neck 的数据集混采**。

#### C.1 单数据集训练

```bash
G1_SONIC_DATA_ROOT=./data/g1_sonic_lerobot \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/g1_sonic_training.sh
```

#### C.2 多数据集（多任务）混合训练

训练脚本会把所有 root 填入 `mixture_spec[0].dataset_path.g1_sonic`，由 `ShardedLeRobotMixtureDataset` 按 episode 级别混采。每个 root 都保留各自在 Step A 写入的 `annotation.task` 文本。

两种传入方式（优先级从高到低）：

```bash
# 方式 1：显式罗列，以冒号 (:) 分隔
G1_SONIC_DATA_ROOTS=./data/g1_sonic_lerobot_0422/pick_place_1:./data/g1_sonic_lerobot_0422/pour_water_1 \
OUTPUT_DIR=./checkpoints/dreamzero_g1_sonic_0422 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/g1_sonic_training.sh

# 方式 2：指定父目录，自动枚举含 meta/embodiment.json 的子目录
<!-- Historical resource-allocation detail omitted. -->
G1_SONIC_DATA_ROOTS_DIR=./data/g1_sonic_lerobot_0422 \
OUTPUT_DIR=./checkpoints/dreamzero_g1_sonic_0422 \
bash scripts/train/g1_sonic_training.sh
```

说明：

- 启动时会打印解析到的 root 列表，先用它确认选取无误再等训练启动。
- 想排除某个子任务时，要么从 mapping JSON 里移除并重新转换，要么改用方式 1 手动列出；方式 2 会把父目录下所有合法数据集都拉进来。
- 若三种环境变量同时设置，优先级：`G1_SONIC_DATA_ROOTS` > `G1_SONIC_DATA_ROOTS_DIR` > `G1_SONIC_DATA_ROOT`。

#### C.3 里程碑 checkpoint 保留（`scripts/train/milestone_keeper.sh`）

HF Trainer 的 `save_total_limit` 只能「保留最新 N 个」，无法钉住特定步（比如 5000/10000/15000/20000）。`milestone_keeper.sh` 是一个**独立后台脚本**，和训练进程无耦合，周期性扫 `$OUTPUT_DIR/checkpoint-*`，把步数满足 `step % MILESTONE_STEPS == 0` 的目录**硬链接**到 `$OUTPUT_DIR/kept/checkpoint-<step>/`。

- `cp -al` 硬链接和原 checkpoint 共享 inode。Trainer 按 `save_total_limit` 删原目录之后，硬链接仍然存在（inode 引用计数不为 0），**磁盘不会翻倍**（原目录存在期间两份共用一份实际数据）。
- 和训练脚本**完全解耦**——训练中途随时可以启、随时可以停，不会影响训练进程。

**用法**：在训练启动后（或同时）另开一个终端跑

```bash
OUTPUT_DIR=./checkpoints/dreamzero_g1_sonic_0422 \
MILESTONE_STEPS=5000 \
bash scripts/train/milestone_keeper.sh
```

丢后台并写日志：

```bash
OUTPUT_DIR=./checkpoints/dreamzero_g1_sonic_0422 MILESTONE_STEPS=5000 \
    nohup bash scripts/train/milestone_keeper.sh >> /tmp/keeper.log 2>&1 &
```

**环境变量**：

| 变量 | 默认 | 说明 |
|---|---|---|
| `OUTPUT_DIR` | （必填） | 训练产出目录 |
| `MILESTONE_SPECS` | *空* | 显式步数列表（逗号分隔），例如 `"2500,5000,7500,10000"`。设了就覆盖 `MILESTONE_STEPS` |
| `MILESTONE_STEPS` | `5000` | 等间隔模式：每多少步保一个里程碑；设 `0` 关闭 |
| `POLL_INTERVAL` | `20`（秒） | 扫描周期；需 < save_steps 一次的耗时 |
| `ONCE` | `0` | 设 `1` 只扫一遍就退出（用于事后补一刀） |

**非等间隔例子**（前期密一点，后期松一点）：

前台跑（调试/观察用）：

```bash
OUTPUT_DIR=./checkpoints/dreamzero_g1_sonic_0422 \
MILESTONE_SPECS="2500,5000,7500,10000" \
bash scripts/train/milestone_keeper.sh
```

后台跑（长时间训练用）：

```bash
OUTPUT_DIR=./checkpoints/dreamzero_g1_sonic_0422 \
MILESTONE_SPECS="2500,5000,7500,10000,15000,20000" \
    nohup bash scripts/train/milestone_keeper.sh >> /tmp/keeper.log 2>&1 &
```

**注意**：

- watcher 会跳过"最近 `POLL_INTERVAL` 秒内仍在写"的 checkpoint，下一轮再试，避免抓到半成品。
- 里程碑检测是幂等的——已经存在 `kept/checkpoint-N/` 就不再重复。
- 被 kill 或 Ctrl+C 不会影响 kept 里已有的内容，下次再启动从头扫描即可。
- 想用的 checkpoint 直接从 `$OUTPUT_DIR/kept/checkpoint-N/` 读即可，结构和普通 checkpoint 完全一样。

#### C.4 预训练/训练起点
通过使用g1_sonic_training.sh 和 pretrain.sh时指定
```bash
PRETRAINED_MODEL_PATH=... 
```

脚本自动skip_component_loading 为true，从而skip load wan模型，并从pretrained model 开始（如agibot）；反之如果不指定，脚本默认PRETRAINED_MODEL_PATH为none且skip_component_loading 为false, 则从wan模型ckpt开始。

---

for boqian single:
```bash
G1_SONIC_DATA_ROOT=/hfm/boqian/liboqian_data/data/real_data/gear/g1/Pick_bottle_and_turn_and_pour_into_cup_sonic \
OUTPUT_DIR=./checkpoints/dreamzero_g1_sonic_pickbottle_0.5attend_video \
MAX_STEPS=30000 \
SAVE_STEPS=6000 \
PER_DEVICE_BS=4 \
<!-- Historical resource-allocation detail omitted. -->
WAN_CKPT_DIR=/hfm/boqian/liboqian_data/checkpoints/Wan2.1-I2V-14B-480P \
TOKENIZER_DIR=/hfm/boqian/liboqian_data/checkpoints/umt5-xxl \
PRETRAINED_MODEL_PATH=/hfm/boqian/liboqian_data/checkpoints/DreamZero-AgiBot \
MAX_STATE_DIM=43 \
MAX_ACTION_DIM=78 \
bash scripts/train/g1_sonic_training.sh # don't forget to check all args in it. 
```


for boqian multi:
```bash
<!-- Historical resource-allocation detail omitted. -->
G1_SONIC_DATA_ROOTS_DIR=/hfm/boqian/liboqian_data/data/real_data/gear/g1/g1_sonic_lerobot_0422 \
OUTPUT_DIR=./checkpoints/dreamzero_g1_sonic_0422 \
MAX_STEPS=20000 \
SAVE_STEPS=2500 \
PER_DEVICE_BS=4 \
<!-- Historical resource-allocation detail omitted. -->
WAN_CKPT_DIR=/hfm/boqian/liboqian_data/checkpoints/Wan2.1-I2V-14B-480P \
TOKENIZER_DIR=/hfm/boqian/liboqian_data/checkpoints/umt5-xxl \
MAX_STATE_DIM=43 \
MAX_ACTION_DIM=78 \
bash scripts/train/g1_sonic_training.sh # don't forget to check all args in it. 
```
---


### Step D: 真机推理（Server / Client / Test Client）

三个脚本位于 `scripts/serve/`，server 和 client 必须**同时**带 `--include-neck`、并且 ckpt 是 g1_sonic_neck 训出来的，否则维度对不上会立刻 assert。

**E1. 启动推理服务器**

不含 neck（默认）：

```bash
export CUDA_VISIBLE_DEVICES=0
<!-- Historical resource-allocation detail omitted. -->
    scripts/serve/g1_sonic_server.py \
    --port 5000 \
    --enable-dit-cache \
    --model-path ./checkpoints/dreamzero_g1_sonic_throw_trash_wan/checkpoint-8500 \
    --warmup-mode both
```

含 neck：

```bash
export CUDA_VISIBLE_DEVICES=0
<!-- Historical resource-allocation detail omitted. -->
    scripts/serve/g1_sonic_server.py \
    --port 5000 \
    --enable-dit-cache \
    --include-neck \
    --model-path ./checkpoints/dreamzero_g1_sonic_throw_trash_wan/checkpoint-8500 \
    --warmup-mode both
```

服务器在 `ws://0.0.0.0:5000` 监听。返回的 action 维度：默认 `(N, 78)`，加 `--include-neck` 时 `(N, 80)`。

> **`--save-dumps`（默认关闭）**：是否保存每个 chunk 的调试产物（输入帧、VAE 解码出的预测视频、state/action 的 npy、side-by-side 对比视频等）。开启后每个 chunk 会**额外跑一次 VAE decode** 并写入大量文件，会明显拖慢推理；同时预测张量会一直累积、reset 时再整段解码一次。默认关闭以保持原始推理速度，只有确实需要这些可视化/落盘产物时才加 `--save-dumps`。

**E2. 真机 Client（连接机器人）**

```bash
python scripts/serve/g1_sonic_client.py \
    --policy-host localhost --policy-port 5000 \
    --prompt "pour water"
# 含 neck：
python scripts/serve/g1_sonic_client.py \
    --policy-host localhost --policy-port 5000 \
    --prompt "..." --include-neck
```

注意：

- `g1_sonic_client.py` 中的 `RSCamera` 和动作执行部分需要根据实际机器人接口修改（标注了 `TODO`）。
- `--include-neck` 会让 client 把 `state["neck"]` 一起发给 server。当前 `WBCStateReader._recv_loop` 里 neck 字段名兜底为 `data["neck_q_measured"]`（找不到就用 `[0,0]`）；真机若 neck 字段名不一样，到 [g1_sonic_client.py](scripts/serve/g1_sonic_client.py) 里搜 `TODO(neck)` 改成实际名字。
- `TokenPublisher.publish_token` 在含 neck 模式下，目前**只把 hand_joints + token 通过 Protocol v4 发给下游 WBC**，neck 这 2 维只暂存在 `_last_neck`、不发 ZMQ；如果你需要把 neck 也发给 WBC，到同一处 `TODO(neck)` 扩展 `pack_pose_message`。

**E3. Open-loop Test Client（无需机器人）**

用已转换的 LeRobot 视频回放测试，比对 GT：

```bash
export CUDA_VISIBLE_DEVICES=0
PYTHONPATH=. python scripts/serve/g1_sonic_test_client.py \
    --host localhost --port 5000 \
    --video-dir ./data/g1_sonic_lerobot_0422/pour_water_1/videos/chunk-000/observation.images.head \
    --video-name episode_000000.mp4 \
    --num-chunks 200 \
    --prompt "grasp the transparent bottle and pour water into the kettle" \
    --action-only
```

含 neck（数据集和 ckpt 都是 neck 变体）：

```bash
export CUDA_VISIBLE_DEVICES=0
PYTHONPATH=. python scripts/serve/g1_sonic_test_client.py \
    --host localhost --port 5000 \
    --video-dir ./data/g1_sonic_lerobot_throw_trash/videos/chunk-000/observation.images.head \
    --video-name episode_000000.mp4 \
    --num-chunks 200 \
    --prompt "pick the white toy and turn left and walk and throw it into the trash can" \
    --action-only \
    --include-neck
```

输出：默认打印 overall MSE、hand_joints MSE、token MSE；加 `--include-neck` 还会多打 neck MSE。如果 parquet 里的 state/action 维度和 flag 不一致会立刻 assert（可以用来当数据/flag 是否对齐的快速自检）。

---

## 5. 关键配置位置

- 数据配置：`groot/vla/configs/data/dreamzero/g1_sonic_relative.yaml`
- 基础模态注册：`groot/vla/configs/data/dreamzero/base_48_wan_fine_aug_relative.yaml`
- Embodiment 枚举：`groot/vla/data/schema/embodiment_tags.py`
- projector index 映射：`groot/vla/configs/model/dreamzero/transform/base.yaml`

---

## 6. 常见问题

### 6.1 维度不一致

不含 neck（默认）：
- `max_state_dim=43`
- `max_action_dim=78`

含 neck（`INCLUDE_NECK=1` / `--include-neck`）：
- `max_state_dim=45`
- `max_action_dim=80`
- `meta/embodiment.json` 中 embodiment_tag 是 `g1_sonic_neck`

### 6.2 加载 AgiBot 权重时 size mismatch

正常现象。训练脚本通过 `++action_head_cfg.config.skip_component_loading=true` 跳过不匹配层，冷启动学习。

### 6.3 `frame_seqlen` 断言失败

当前 `176x320` 配置下使用 `frame_seqlen=220`，不要使用 `880`。

---

## 7. 最小自检清单

不含 neck（默认）：

- `meta/embodiment.json` 中是 `g1_sonic`
- `meta/modality.json` 动作 key 为 `hand_joints / token`
- parquet 中 `observation.state` 向量长度是 `43`
- parquet 中 `action` 向量长度是 `78`
- 训练脚本能在 `SMOKE_TEST=1` 下跑通初始化
- 评估脚本可生成 `mse.txt` 与 `all_action_dims.png`

含 neck（`INCLUDE_NECK=1`）：

- `meta/embodiment.json` 中是 `g1_sonic_neck`
- `meta/modality.json` 状态 key 为 `qpos / hand_joints / neck`，动作 key 为 `hand_joints / neck / token`
- parquet 中 `observation.state` 向量长度是 `45`
- parquet 中 `action` 向量长度是 `80`
- 训练脚本启动后日志里能看到 `[MODE] G1 Sonic (neck variant): state=45, action=80, embodiment=g1_sonic_neck`

