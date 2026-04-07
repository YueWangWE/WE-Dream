# G1 单视角 LoRA 脚本使用文档（当前版本）

本文档对应仓库里当前已经落地的 G1 单视角（`g1_head_single`）脚本与配置，目标是：

- 用 HDF5 原始数据转换出 DreamZero 可训练格式
- 生成 GEAR 元数据
- 启动 LoRA 微调
- 做离线 open-loop 评估

---

## 1. 当前数据约定（已按最新需求更新）

当前约定以 `scripts/data/g1_head_single_mapping.json` 为准：

- 视频：仅 `video.head`
- 状态（总 71 维）：
  - `state.body_core`: `[0, 31)`
  - `state.wuji_hand_left`: `[31, 51)`
  - `state.wuji_hand_right`: `[51, 71)`
- 动作（总 75 维）：
  - `action.body`: `[0, 35)`（**35 维整体，不拆分**）
  - `action.wuji_hand_left`: `[35, 55)`
  - `action.wuji_hand_right`: `[55, 75)`
- **不使用 `action_neck`**

对应脚本和配置均已同步：

- `scripts/data/convert_g1_hdf5_to_lerobot.py`
- `groot/vla/configs/data/dreamzero/base_48_wan_fine_aug_relative.yaml`
- `groot/vla/configs/data/dreamzero/g1_head_single_relative.yaml`
- `scripts/open_loop_g1.py`

---

## 2. 脚本清单与职责

### 2.1 `scripts/data/g1_head_single_mapping.json`

定义字段映射、拼接顺序、维度与相对动作 key。

### 2.2 `scripts/data/convert_g1_hdf5_to_lerobot.py`

将原始 G1 HDF5 转换成 LeRobot 样式目录：

- `data/chunk-xxx/episode_xxxxxx.parquet`
- `videos/chunk-xxx/observation.images.head/episode_xxxxxx.mp4`
- `meta/info.json`
- `meta/g1_head_single_mapping.json`

### 2.3 `scripts/data/convert_lerobot_to_gear.py`

在 `meta/` 下生成 DreamZero 训练所需元数据：

- `modality.json`
- `embodiment.json`
- `stats.json`
- `relative_stats_dreamzero.json`
- `tasks.jsonl`
- `episodes.jsonl`

### 2.4 `scripts/train/g1_head_single_training.sh`

启动 G1 单视角 LoRA 训练（支持 `SMOKE_TEST=1` 快速冒烟）。

### 2.5 `scripts/open_loop_g1.py`

离线 open-loop 推理评估，输出：

- `mse.txt`
- `all_action_dims.png`

---

## 3. 环境前提

- 建议使用 `dreamzero` conda 环境
- 可执行 `python`、`torch.distributed`、`opencv-python`、`h5py`、`pandas`、`pyarrow`
- 本地模型目录可用：
  - `./checkpoints/Wan2.1-I2V-14B-480P`
  - `./checkpoints/umt5-xxl`
  - `./checkpoints/DreamZero-AgiBot`

---

## 4. 端到端命令（推荐顺序）

以下命令默认在仓库根目录执行。

### 本文档默认任务文本（单任务 pickbread）

本流程固定使用单任务指令：

`pick up bread`

即在数据转换时统一写入 `annotation.task="pick up bread"`，不再使用文件名当任务文本。

### Step A: HDF5 -> LeRobot

```bash
PATH="/home/liangh/miniconda3/envs/dreamzero/bin:$PATH" \
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/data/convert_g1_hdf5_to_lerobot.py \
  --input-glob "data/*scancode*_robot_31D.hdf5" \
  --output-root "data/g1_head_single_lerobot_scancode" \
  --task-text "scan the barcode and pack the toy up" \
  --train-ratio 0.8 \
  --val-ratio 0.1 \
  --test-ratio 0.1 \
  --fps 30 \
  --chunk-size 1000 \
  --overwrite
```

调试小样本可加：

```bash
--max-episodes-per-file 1
```

说明：

- 这里的 `--task-text "pick up bread"` 会把该批数据的 `annotation.task` 统一写成该文本。
- 后续 `convert_lerobot_to_gear.py` 会据此生成 `meta/tasks.jsonl`。
- 评估时使用 `--use_dataset_prompt` 即会读取这条文本作为 prompt。
- `--train-ratio/--val-ratio/--test-ratio` 会直接写入 `meta/info.json` 的 `splits`。
- 训练数据加载器会读取 `meta/info.json` 的 `splits`，并按配置中的 `split: train` 只加载训练集。

### Step B: LeRobot -> GEAR 元数据

```bash
PATH="/home/liangh/miniconda3/envs/dreamzero/bin:$PATH" \
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/data/convert_lerobot_to_gear.py \
  --dataset-path "data/g1_head_single_lerobot_scancode" \
  --embodiment-tag g1_head_single \
  --state-keys '{"body_core":[0,31],"wuji_hand_left":[31,51],"wuji_hand_right":[51,71]}' \
  --action-keys '{"body":[0,35],"wuji_hand_left":[35,55],"wuji_hand_right":[55,75]}' \
  --task-key annotation.task \
  --force
```

当前配置使用全绝对动作（不做 relative action），因此这里不传 `--relative-action-keys`。

### Step C: 训练（默认方案A，可先 smoke）

当前训练脚本默认是 **方案A（推荐）**：不使用 PCA，直接按 `state=71 / action=75` 训练；加载 `DreamZero-AgiBot` 时会自动跳过 shape 不匹配层（冷启动学习这些层）。

先做 smoke：

```bash
G1_HEAD_SINGLE_DATA_ROOT=./data/g1_head_single_lerobot \
SMOKE_TEST=1 \
<!-- Historical resource-allocation detail omitted. -->
bash scripts/train/g1_head_single_training.sh


<!-- Historical resource-allocation detail omitted. -->
```

正式训练时把 `SMOKE_TEST=1` 去掉，并按资源调整 `NUM_GPUS`。
当前 `g1_head_single_relative.yaml` 已设置 `dataset_kwargs.split=train`，会严格只用 train split。

---

### Step D: 离线评估

```bash
PATH="/home/liangh/miniconda3/envs/dreamzero/bin:$PATH" \
CUDA_VISIBLE_DEVICES=3 \
MASTER_PORT=29572 \
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/open_loop_g1.py \
  --model_path ./checkpoints/dreamzero_g1_head_single_full_scancode/checkpoint-10000 \
  --dataset_path ./data/g1_head_single_lerobot_scancode \
  --device cuda:0 \
  --num_samples 20 \
  --split test \
  --use_dataset_prompt \
  --save_video_pred \
  --save_gt_video \
  --obs_frames 1 \
  --random_sample \
  --random_seed 42 \
  --output_dir results_g1_head_single_full_scancode_2/sample
```

如果希望动作评估按 chunk 内顺序取（而不是固定取 horizon 第 0 个），加：

```bash
  --action_pick_mode sequential
```

如果希望“一个 chunk 预测一次，消费完再预测下一个 chunk”（更接近缓存式执行），用：

```bash
  --action_pick_mode sequential_cached
```

默认是：

```bash
  --action_pick_mode first
```

导出一个完整 episode 的对比视频（左侧 GT、右侧 PRED，左上角叠加 instruction）：

```bash
PATH="/home/liangh/miniconda3/envs/dreamzero/bin:$PATH" \
CUDA_VISIBLE_DEVICES=1 \
MASTER_PORT=29601 \
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/open_loop_g1.py \
  --model_path ./checkpoints/dreamzero_g1_head_single_full_scancode/checkpoint-10000 \
  --dataset_path ./data/g1_head_single_lerobot_scancode \
  --device cuda:0 \
  --split test \
  --obs_frames 1 \
  --use_dataset_prompt \
  --export_episode_id 52 \
  --episode_pred_pick last \
  --episode_output_name episode_000052_test.mp4 \
  --output_dir results_g1_head_single_full_scancode_2 \
  --video_pred_fps 30
```

导出一个完整 episode 的 **四宫格离线 action sim 测试视频**（`GT / PRED / G1 sim / Wuji sim`）：

```bash
MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
PATH="/home/liangh/miniconda3/envs/dreamzero/bin:$PATH" \
CUDA_VISIBLE_DEVICES=3 \
MASTER_PORT=29602 \
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/open_loop_g1.py \
  --model_path ./checkpoints/dreamzero_g1_head_single_full_scancode/checkpoint-10000 \
  --dataset_path ./data/g1_head_single_lerobot_scancode \
  --device cuda:0 \
  --split train \
  --obs_frames 1 \
  --use_dataset_prompt \
  --export_episode_id 10 \
  --export_episode_quad \
  --action_pick_mode sequential_cached \
  --video_pick_mode sequential \
  --next_obs_mode state_match \
  --state_match_min_advance -1 \
  --state_match_lookahead 50 \
  --episode_pred_pick first \
  --wuji_hand_side both \
  --sim_viz_root ./humdex/act/sim_viz \
  --episode_output_name episode_000010_quad_chunk_2.mp4 \
  --output_dir results_g1_head_single_full_scancode_2 \
  --video_pred_fps 30 \
  --print_chunk_meta
```

四宫格模式说明：

- `--export_episode_quad`：启用四宫格导出模式（GT、PRED、G1_SIM、WUJI_SIM）。
- `--action_pick_mode`：`first`（默认）/`sequential`（每步按 `i%H` 取）/`sequential_cached`（每个 chunk 只预测一次，按序消费）。
- `--video_pick_mode`：`static`（默认，受 `--episode_pred_pick first/last` 控制）/`sequential`（按 action chunk 进度映射到视频帧，24:8 时会是 `0,0,0,1,1,1,...,7,7,7`，不会循环回 0）。
- `--next_obs_mode`：`sequential`（默认，按时间顺序进入下个 chunk）/`state_match`（用当前 chunk 最后 action 映射出的伪 state，在后续窗口内匹配最接近的 `observation.state`，并跳到对应帧作为下个 chunk 输入）。
- `state_match` 当前采用 **仅 body 29-DoF 关节**匹配：使用 `action.body` 的后 29 维，对齐到 `state.body_core` 的后 29 维做最近邻（MSE）。
- `--state_match_min_advance`：`state_match` 搜索起点的最小前进步数。默认 `-1` 表示自动使用当前 `action_horizon`（如 24），避免总匹配到“几乎下一帧”造成重复起始帧。
- `--state_match_tie_eps`：当多个候选帧的匹配误差与最小误差差距很小（`<= eps`）时，优先选择更靠前的帧（默认 `1e-4`）。
- `--state_match_lookahead`：`state_match` 模式的搜索窗口大小（默认 120 帧）。
- 当 `state_match` 在尾部无法继续前进（`next_start <= chunk_start`）时，导出会提前结束，避免反复写入同一末尾帧。
- `--sim_viz_root`：指向 `humdex` 的 `sim_viz` 目录（里面要有 `visualizers.py` 和 `assets/`）。
- `--wuji_hand_side`：`left/right/both`，控制 Wuji 手部 sim 面板显示哪只手（`both` 时左右手会并排后再缩放到一个格子）。
- `--sim_warmup_steps`：MuJoCo 热启动步数，默认 `80`，可在起始几帧抖动明显时增大。
- 依赖 `mujoco` 和 `onnxruntime`；若缺失会在导出时报错。

```bash
PATH="/home/liangh/miniconda3/envs/dreamzero/bin:$PATH" \
CUDA_VISIBLE_DEVICES=2 \
MASTER_PORT=29571 \
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/open_loop_g1.py \
  --model_path ./checkpoints/dreamzero_g1_head_single_full/checkpoint-10000 \
  --dataset_path ./data/g1_head_single_lerobot \
  --device cuda:0 \
  --split train \
  --obs_frames 1 \
  --use_dataset_prompt \
  --export_episode_id 10 \
  --episode_pred_pick last \
  --episode_output_name episode_000010_train.mp4 \
  --output_dir results_g1_head_single_full_2 \
  --video_pred_fps 30
```

```bash
PATH="/home/liangh/miniconda3/envs/dreamzero/bin:$PATH" \
CUDA_VISIBLE_DEVICES=4 \
MASTER_PORT=29572 \
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/open_loop_g1.py \
  --model_path ./checkpoints/dreamzero_g1_head_single_full/checkpoint-10000 \
  --dataset_path ./data/g1_head_single_lerobot \
  --device cuda:0 \
  --split test \
  --obs_frames 1 \
  --prompt "pick up apple" \
  --export_episode_id 63 \
  --episode_pred_pick last \
  --episode_output_name episode_000063_test.mp4 \
  --output_dir results_g1_head_single_full_2 \
  --video_pred_fps 30
```


    <!-- --prompt "pick up apple" \ -->
  
<!-- train: 0:59
val: 59:67
test: 67:74 -->
说明：  

- `--save_video_pred` 会将模型输出的 `video_pred`（latent）通过 VAE decode 后保存为 mp4。
- `--save_gt_video` 会按同索引保存对齐的 GT 视频片段，便于和预测视频逐条对比。
- 输出文件名形如 `pred_video_000067.mp4`（索引对应全局样本索引）。
- 对应 GT 文件名形如 `gt_video_000067.mp4`。
- 可用 `--video_pred_fps 5` 调整保存视频帧率。
- `--export_episode_id` 会切换到“整集导出模式”，跳过 MSE 统计，直接导出一个整集对比视频。

### Step E: 真机双端测试（server 在 DreamZero，本地执行在 humdex）

新增脚本（放仓库最外层，简洁风格）：

- 服务端启动：`run_g1_realworld_server.sh`
- 本地端启动：`humdex/run_g1_realworld_local_client.sh`
- 服务端实现：`scripts/online/g1_ws_server.py`
- 本地执行实现：`humdex/deploy_real/g1_local_exec_client.py`

你本地已有的进程（按你的要求保持不变）：

- `humdex/scripts/sim2real.sh`
- `humdex/scripts/wuji_hand_qpos_target_redis_single.sh`
- `humdex/scripts/realsense_zmq_pub_g1.sh`

#### E0. 依赖（分开安装）

环境约定：

- 服务器端脚本在 `dreamzero` 环境运行。
- 本地执行脚本在 `humdex` 环境运行。

服务器端（DreamZero）：

```bash
pip install websockets imageio opencv-python msgpack msgpack-numpy
```

本地端（humdex 执行机）：

```bash
pip install websockets pyzmq redis opencv-python msgpack msgpack-numpy
```

#### E1. 服务器（DreamZero）启动推理服务

```bash
bash run_g1_realworld_server.sh
```

服务端会按 session 自动落盘：

- `steps.jsonl`（每一步 action）
- `actions.npz`
- `realtime_vision.mp4`
- `pred_video.mp4`
- `merged_vision_pred.mp4`（左实时 vision，右推理 video，右上角 instru）
- `chunks/chunk_XXXXXX_pred.mp4`（每次推理一个小 video，可直接查看）

#### E2. 本地（humdex）启动执行客户端

```bash
bash run_g1_realworld_local_client.sh
```

说明：

- 当前执行模式是 **chunk 同步阻塞**：一次 infer 返回 action chunk，本地执行完整 chunk 后再请求下一次 infer。
- 本地会将 body/hand action 直接写入 Redis（`action_body_*` + `action_wuji_qpos_target_*`），对齐现有 humdex 执行链路。
- `state` 在本地执行脚本中是 **读 Redis**：`state_body_*`（取前 31）+ `state_wuji_hand_left_*`（20）+ `state_wuji_hand_right_*`（20）拼成 71 维再发给服务端推理。
- 推理视频与实时 vision 的合成在服务器端完成，`end` 时自动收尾导出。

---

## 5. 关键配置位置

- 数据配置：`groot/vla/configs/data/dreamzero/g1_head_single_relative.yaml`
- 基础模态注册：`groot/vla/configs/data/dreamzero/base_48_wan_fine_aug_relative.yaml`
- Embodiment 枚举：`groot/vla/data/schema/embodiment_tags.py`
- projector index 映射：`groot/vla/configs/model/dreamzero/transform/base.yaml`
- 文本模板/拼接处理：`groot/vla/model/dreamzero/transform/dreamzero_cotrain.py`

---

## 6. 常见问题与兼容建议

### 6.1 为什么不再用 `action_neck`？

因为当前约定是 `action_body` 35 维整体作为主躯干动作，不再拆分 neck 通道。这能保证数据定义与你的原始语义一致。

### 6.2 出现维度不一致（如 `Expected ... [1,96] but got [1,64]`）

这通常不是数据转换脚本本身的问题，而是**评估 checkpoint 的配置和当前数据 schema 没完全对齐**。建议：

1. 用当前脚本重新生成数据和元数据（75 维 action）
2. 用当前配置做一次新 smoke 训练，确保产出最新 `experiment_cfg/conf.yaml`
3. 评估时使用与该配置匹配的 checkpoint（避免混用历史 `conf`）

### 6.3 `torchrun` 找不到

`scripts/train/g1_head_single_training.sh` 已内置回退到：

```bash
python -m torch.distributed.run
```

### 6.4 `size mismatch ... [64] vs [96]` / `[32] vs [75]`（加载 AgiBot 权重阶段）

这是模型维度和基座不一致导致的。当前方案中应保持：

- `max_state_dim=71`
- `max_action_dim=75`

并确保训练与评估使用同一版 `experiment_cfg/conf.yaml`。

### 6.5 `wan_video_dit_action_casual_chunk.py` 里 `roped_query.shape` 断言失败

若报错位置类似：

- `assert roped_query.shape[1] == half_seq_len + noisy_image_seq_len + action_horizon + state_horizon`

通常是 `frame_seqlen` 与当前分辨率不匹配导致的 token 计数错误。  
在当前 `176x320` 配置下应使用：

- `frame_seqlen=220`

不要使用 `880`（那是更高分辨率设定下的值）。

---

## 7. 最小自检清单

- `meta/embodiment.json` 中是 `g1_head_single`
- `meta/modality.json` 动作 key 为 `body / wuji_hand_left / wuji_hand_right`
- parquet 中 `action` 向量长度是 `75`
- 训练脚本能在 `SMOKE_TEST=1` 下跑通初始化
- 评估脚本可生成 `mse.txt` 与 `all_action_dims.png`

