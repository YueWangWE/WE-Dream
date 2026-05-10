# FastWAM G1 SONIC 真实环境本地教程

本文档用于在本地 GPU 机器和 G1 SONIC 机器人/客户端机器上运行共享的 FastWAM G1 SONIC baseline。
假设你只想使用已发布的 checkpoint 进行 serving 和机器人测试。请将 `/path/to/DreamZero-private` 和
`/path/to/GR00T-WholeBodyControl` 替换为这些仓库的本地路径。

## 协议

FastWAM 使用与 G1 SONIC 客户端相同的轻量级 websocket 协议:

```text
request:
  observation/head        uint8[H,W,3] or uint8[T,H,W,3] RGB
  observation/qpos        float[29]
  observation/hand_joints float[14]
  prompt                  str
  session_id              str

response:
  float32[24,78] = hand_joints[14] + token[64]
```

进行机器人测试时,先在带 GPU 的机器上启动 FastWAM 服务端,然后让 GR00T G1
SONIC 客户端指向该主机。

## 实现说明

- FastWAM serving 位于 `scripts/serve_g1_sonic_server.py`。
- 服务端加载微调过的 `.pt` 权重 checkpoint 及其匹配的 `dataset_stats.json`。
- 服务端复用与 `scripts/open_loop_g1_sonic.py` 相同的 config/model/processor 路径。
- 图像预处理、状态归一化和动作反归一化与 open-loop eval 一致。
- 服务端返回反归一化后的连续 SONIC 动作;不会对 token 做 FSQ 量化。
- Prompt embedding 在服务进程内按 prompt 缓存。
- 相对于第一版 baseline,当前 server 端的改动全部位于
  `baselines/FastWAM/scripts/serve_g1_sonic_server.py` 和
  `baselines/FastWAM/scripts/run_g1_sonic_server.sh`。
- 外部 FastWAM GR00T 客户端位于
  `/scratch/project/prj-02-spatial-intelligence/jwang/code/GR00T-WholeBodyControl/g1_sonic_fastwam_client.py`。
  它支持 `GR00T_ROOT`、`--dry-run`、`--max-chunks`,以及通过
  `--enable-rtc-prefetch --rtc-prefetch-step 15` 启用的实验性 RTC 预取。
- `--warmup-prompt` 配合 `--warmup-calls` 会在接受 websocket 客户端之前用零观测做若干次推理,
  这样机器人的第一个请求就不必再付出 prompt 编码和首次 CUDA 路径的延迟。
- 启动脚本默认 `SEED=0`,这样每个请求都从相同的 diffusion latent 噪声开始。仅在有意测试
  逐请求随机动作时才设 `SEED=none`。
- 启动脚本在 RTC 关闭时默认 `SMOOTH_BOUNDARY_STEPS=4`。它会把每个新 chunk 的前几个动作向上一个
  chunk 的尾部混合,作为 FastWAM 端对 `scripts/serve/g1_sonic_server_liang.py` 中有状态因果连续性
  的替代实现。
- 提供实验性的 inference-only RTC,但默认关闭。用 `ENABLE_RTC=1` 启用。RTC 内部预测 30 个归一化
  动作,为兼容 WBC 返回前 24 个动作,并把新归一化动作 chunk 的前缀硬钳到 shift 后的上一个 chunk。
- 默认拒绝同时启用 RTC 和 boundary smoothing,除非显式允许。要测试当前最佳的 replay 平滑模式,
  请设置 `ENABLE_RTC=1 SMOOTH_BOUNDARY_STEPS=4 ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1`。
- 当 boundary smoothing 生效时,服务端会把 `boundary_raw_l2` 和 `boundary_smoothed_l2` 写入每个
  session 的 `requests.jsonl`。
- 服务端还会记录 `boundary_cont_l2`、`boundary_fsq_l2`,以及 `rtc_active`、`rtc_exec_steps`、
  `rtc_prefix_steps`、`rtc_delay_buffer`、`rtc_reset_reason` 等 RTC 字段。
- 本地保存尽量贴近 Liang server 的布局(在 FastWAM action-only 路径所允许的范围内):
  `session_<time>_<id>/chunk_000000/` 包含 `input_images.npy`、可选的 `input_*.png`、
  `instruction.txt`、`state.npz`、`action.npy`;reset/session 切换/服务端退出会 flush
  session 级的 `actions.npy` 和 `input_video.mp4`。如果客户端发送多帧 `uint8[T,H,W,3]` 图像栈,
  `input_images.npy` 和 `input_*.png` 会保留请求中的所有帧。
- FastWAM action-only serving 不产生解码后的视频预测,所以 Liang 的 `pred_video.mp4` 和
  `side_by_side.mp4` 在该路径下不可用。
- wrapper 默认开启 `DUMP_IMAGES=1` 和 `DUMP_SESSION_VIDEO=1`,以匹配 Liang 风格的本地录制。
  对延迟敏感的实时测试可以设 `DUMP_IMAGES=0`;如果 reset 时的 MP4 编码也太慢,再设
  `DUMP_SESSION_VIDEO=0`。
- 原始的 GR00T `g1_sonic_client.py` 保持不变。
- FastWAM 在 GR00T 仓库中使用一份独立的 `g1_sonic_fastwam_client.py` 副本。
- `--dry-run --max-chunks N` 会查询相机/状态/服务端,但不会发送 WBC start/stop/token 消息。
- `docs/tmp/g1_sonic_fake_robot_feeds.py` 仅是本地无机器人测试辅助脚本。它会回放 raw 数据集的
  图像/状态作为伪造的 RealSense 和 WBC 数据流,以便端到端测试外部 GR00T dry-run 客户端。

## 1. 准备本地文件

下载 Google Drive 上的 eval/serving 包,并确认:

```bash
export CKPT=/home/liangh/DreamZero-private/checkpoints/FastWAM/step_016400.pt
export STATS=/home/liangh/DreamZero-private/checkpoints/FastWAM/dataset_stats.json
export PROMPT="pick up the green grapes and place it into the green bowl"
```

每个新开的、要运行下面命令的终端都需要重新设置这些变量。

checkpoint 和 stats 必须来自同一次训练运行。当前已知可用的包:

```text
<!-- Historical resource-allocation detail omitted. -->
  checkpoints/weights/step_005300.pt
  dataset_stats.json
```

最新一次本地连通性测试使用的是:

```text
<!-- Historical resource-allocation detail omitted. -->
  checkpoints/weights/step_017000.pt
  dataset_stats.json
```

该测试的总结见:

```text
docs/tmp/2026-04-30_g1_sonic_latest_ckpt_server_client_test.md
```

Serving 机器还需要在 `$FASTWAM_CHECKPOINT_DIR/Wan-AI/` 下的 FastWAM Wan 资源。
除非额外拷贝过,否则它们不会包含在小的 Google Drive eval 包中。

## 2. 刷新 FastWAM 环境

拉取 serving 脚本之后请运行此步骤,因为 websocket serving 引入了少量协议依赖:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
uv pip install --python "$FASTWAM_UV_ENV/bin/python" -e .
```

快速依赖冒烟测试:

```bash
source "$FASTWAM_UV_ENV/bin/activate"
python - <<'PY'
import fastwam
import websockets
import msgpack_numpy
import openpi_client
import cv2
print("FastWAM real-world deps OK")
PY
```

如果想从同一个 FastWAM uv 环境中运行外部 GR00T dry-run 客户端,还需要安装
`g1_sonic_fastwam_client.py` 用到的客户端依赖:

```bash
uv pip install --python "$FASTWAM_UV_ENV/bin/python" pyzmq onnxruntime scipy
```

在机器人/客户端机器上,这些依赖可能已经装在 GR00T 环境里了。

## 3. 启动本地 FastWAM 服务端

```bash
export DREAMZERO_ROOT=/home/liangh/DreamZero-private
cd "$DREAMZERO_ROOT/baselines/FastWAM"
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
export CKPT=/home/liangh/DreamZero-private/checkpoints/FastWAM/step_016400.pt
export STATS=/home/liangh/DreamZero-private/checkpoints/FastWAM/dataset_stats.json
export PROMPT="pick up the green grapes and place it into the green bowl"

# 每个 session 的 dump(输入帧 + action chunk + 计时 jsonl)会落到 $OUTPUT_DIR。
# 默认遵循 scripts/serve/g1_sonic_server_liang.py:
#   <checkpoint-parent>/real_world_eval_gen_<YYYYMMDD>_<EVAL_INDEX>/<checkpoint-name>
# 传 OUTPUT_DIR=none 可关闭录制。除非命令行显式传入,否则 wrapper 会忽略 .env 中的 OUTPUT_DIR。
# 实时测试时,默认是确定性的,且在 RTC 关闭时启用 boundary smoothing:
#   SEED=0 SMOOTH_BOUNDARY_STEPS=4 DUMP_IMAGES=1 DUMP_SESSION_VIDEO=1 DUMP_VIDEO_FPS=5
bash scripts/run_g1_sonic_server.sh
```

推荐的实验性 RTC + smoothing 模式:

```bash
ENABLE_RTC=1 \
SMOOTH_BOUNDARY_STEPS=4 \
ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1 \
RTC_NUM_INFERENCE_STEPS=8 \
bash scripts/run_g1_sonic_server.sh
```

RTC 默认参数在不重训练的前提下尽量对齐 Psi-0 风格的 sonic serving:

```text
RTC_PREDICTION_HORIZON=30
RTC_MIN_EXEC_HORIZON=15
RTC_DELAY_BUFFER_SIZE=6
RTC_INIT_DELAY=6
RTC_MAX_DELAY=8
RTC_CONTROL_HZ=30
RTC_NUM_INFERENCE_STEPS=8
RTC_RESET_IDLE_SEC=30
```

如果 `ENABLE_RTC=1` 而未设置 `SMOOTH_BOUNDARY_STEPS`,wrapper 会把 smoothing 默认设为 `0`。
仅在有意测试组合模式时设置 `ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1`。

上面的 wrapper 只是便利;等价的直接调用如下:

```bash
PYTHONPATH="$DREAMZERO_ROOT:$PWD/src:${PYTHONPATH:-}" \
python scripts/serve_g1_sonic_server.py \
  --checkpoint "$CKPT" \
  --dataset-stats "$STATS" \
  --port 5000 \
  --device cuda:0 \
  --num-inference-steps 5 \
  --warmup-prompt "$PROMPT" \
  --warmup-calls 3 \
  --seed 0 \
  --rand-device cuda:0 \
  --smooth-boundary-steps 4 \
  --dump-every 1 \
  --dump-images \
  --dump-session-video \
  --dump-video-fps 5 \
  --output-dir "$(dirname "$CKPT")/real_world_eval_gen_$(date +%Y%m%d)_0/$(basename "$CKPT")"
```

直接调用 RTC + smoothing 时再加上:

```bash
  --enable-rtc \
  --rtc-prediction-horizon 30 \
  --rtc-min-exec-horizon 15 \
  --rtc-delay-buffer-size 6 \
  --rtc-init-delay 6 \
  --rtc-max-delay 8 \
  --rtc-control-hz 30 \
  --rtc-num-inference-steps 8 \
  --rtc-reset-idle-sec 30 \
  --smooth-boundary-steps 4 \
  --allow-rtc-with-boundary-smoothing
```

保持此终端运行。健康的启动日志类似:

```text
Ready: image=320x192 action_horizon=24 action_dim=78 device=cuda:0
Running warmup inference for prompt: ...
Warmup 3/3 finished in ...
Serving FastWAM G1 SONIC policy on ws://0.0.0.0:5000
```

`--warmup-prompt` 请使用机器人实际运行时使用的 prompt。如果机器人将使用不同的任务
prompt,请先用该 prompt 重启或预热。

## 4. 本地合成协议冒烟测试

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
export PROMPT="pick up the object and place it"

python scripts/smoke_g1_sonic_ws_client.py \
  --host localhost \
  --port 5000 \
  --prompt "$PROMPT"
```

预期:

```text
"ok": true
"action_shape": [24, 78]
"action_dtype": "float32"
```

预热完成后,第一个外部请求应远低于 0.8 秒的 action chunk 预算。在已测试的本地
loopback 等价场景中,`num_inference_steps=5` 在预热后每个 chunk 大约 `0.27s`。

## 5. 可选: 本地原始数据集 Loopback

如果 serving 机器上有 0422 raw 数据,这是最佳的无机器人检查方式,因为它会通过同一个
websocket 协议发送真实的 raw 图像/状态,并与 raw 动作进行比较:

```bash
cd /path/to/DreamZero-private/baselines/FastWAM
source scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"
export PROMPT="pick up the object and place it"
RAW_DATASET_ROOTS_DIR="$FASTWAM_G1_SONIC_RAW_ROOT"
TASK_MAPPING_JSON="$FASTWAM_G1_SONIC_MAPPING_JSON"

python scripts/raw_g1_sonic_ws_loopback_client.py \
  --host localhost \
  --port 5000 \
  --dataset-roots-dir "$RAW_DATASET_ROOTS_DIR" \
  --task-mapping-json "$TASK_MAPPING_JSON" \
  --task-name pick_place_1 \
  --episode-index 0 \
  --num-chunks 2 \
  --prompt "$PROMPT"
```

预期:

```text
"ok": true
"num_chunks": 2
"avg_elapsed_s": < 0.8
```

当前使用 `step_005300.pt` 已验证的运行在预热后产生的 raw loopback chunk 大约 `0.26s`。
具体的 L1/MSE 会随 prompt 和 checkpoint 变化,但在上机之前,动作 shape、有限值以及延迟预算
应都通过。

最近一次使用 `step_017000.pt`、`NUM_INFERENCE_STEPS=5`、`SEED=0` 和 `SMOOTH_BOUNDARY_STEPS=4`
的本地测试在 3 个 raw loopback chunk 上得到平均延迟 `0.223s`、平均 MSE `0.001087`、平均 token
MSE `0.001071`。

最近一次显式指定 `OUTPUT_DIR`、`ENABLE_RTC=1`、`SMOOTH_BOUNDARY_STEPS=4`、
`ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=1` 和 `RTC_NUM_INFERENCE_STEPS=8` 的功能冒烟,验证了 3 个
websocket chunk、`[24,78]` 的动作输出、第一个 chunk 之后的 RTC 激活、每个 chunk 的文件、session
级 `actions.npy` 和 session 级 `input_video.mp4`。另一次单独的多帧请求验证了 `input_images.npy`
shape 为 `[4,480,640,3]`,并附带 4 个 `input_*.png` 文件。

最新一次受控的 3-chunk replay 对比使用 `step_017000.pt`、同一个 raw episode
(`pick_place_1/episode_0`)、`NUM_INFERENCE_STEPS=8`,prompt 为
`pick up the red box and pour water into the orange cup`。

| 模式 | chunk 1 FSQ boundary L2 | chunk 2 FSQ boundary L2 | 备注 |
| --- | ---: | ---: | --- |
| baseline,无 smoothing | `0.4103` | `0.4133` | 各 chunk 互相独立 |
| 仅 smoothing,4 steps | `0.1572` | `0.1435` | 当前非 RTC 默认行为 |
| 仅 RTC | `0.2177` | `0.2138` | 优于无 smoothing,劣于 smoothing-only |
| RTC + smoothing,4 steps | `0.0911` | `0.0916` | 这次小型 replay 冒烟中最优 boundary 指标 |

请谨慎解读该表: 这是一个简短的 replay 冒烟,而不是真实机器人成功标准。尽管如此,它提示当前
最佳的实时候选方案是 RTC + smoothing 加上客户端预取。

## 6. GR00T 机器人客户端 Dry Run

在机器人/客户端机器上的 GR00T 仓库中运行此步骤。`--dry-run` 仍会读取相机/状态并
查询 FastWAM websocket 服务端,但不会发送 WBC start/stop/token 消息:

```bash
cd /path/to/GR00T-WholeBodyControl
export PROMPT="pick up the object and place it"

GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT" \
  --dry-run \
  --max-chunks 2
```

实验性的 RTC 预取 dry run:

```bash
GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT" \
  --dry-run \
  --max-chunks 3 \
  --enable-rtc-prefetch \
  --rtc-prefetch-step 15
```

设置了 `--enable-rtc-prefetch` 后,客户端会在执行当前 24 步 chunk 进行到第 15 步动作时启动
下一次推理。预取请求只发送最新的 RGB 帧,并附带 RTC 元信息(`rtc_prefetch=true`、
`rtc_exec_steps=15`、`rtc_request_step=15`,以及上一次客户端 elapsed ticks(若有))。响应到达后,
客户端会在 elapsed-tick 交接索引处切换到返回的新 chunk。

如果 GR00T 的 Python 环境缺少 `cv2`、`zmq` 或 `openpi_client`,可以使用 FastWAM 的 uv 环境:

```bash
cd /path/to/DreamZero-private
source baselines/FastWAM/scripts/fastwam_env.sh
GR00T_ROOT=/path/to/GR00T-WholeBodyControl \
  "$FASTWAM_UV_ENV/bin/python" \
  /path/to/GR00T-WholeBodyControl/g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT" \
  --dry-run \
  --max-chunks 3 \
  --enable-rtc-prefetch \
  --rtc-prefetch-step 15
```

如果服务端在另一台机器上,请将 `<server-host>` 替换为 GPU 服务器的 IP。如果服务端和
客户端在同一台机器上,使用 `localhost`。

预期的 dry-run 输出应展示 chunk shape 和动作范围,并在 `--max-chunks` 后退出:

```text
[DryRun] Chunk 1: shape=(24, 78), range=[...]
[DryRun] Chunk 2: shape=(24, 78), range=[...]
[DryRun] Reached max_chunks=2; stopping.
```

最新一次连通性测试中所用的本地无机器人 dry run,需要先从 DreamZero 仓库启动伪相机/状态数据流:

```bash
cd /path/to/DreamZero-private
source baselines/FastWAM/scripts/fastwam_env.sh
source "$FASTWAM_UV_ENV/bin/activate"

python docs/tmp/g1_sonic_fake_robot_feeds.py \
  --episode-dir "$FASTWAM_G1_SONIC_RAW_ROOT/pick_place_1/episode_0" \
  --camera-host 127.0.0.1 \
  --camera-port 5558 \
  --wbc-host 127.0.0.1 \
  --wbc-port 5557 \
  --wbc-topic g1_debug
```

然后用匹配的 `--camera-host/--wbc-host` `127.0.0.1` 运行 `g1_sonic_fastwam_client.py --dry-run`。
最近一次本地测试中,外部客户端收到 3 个 chunk,总推理时间分别为 `0.363s`、`0.229s`、`0.221s`。

最新一次使用伪数据流的本地 RTC-prefetch dry run 通过,使用了:

```text
--dry-run --max-chunks 3 --enable-rtc-prefetch --rtc-prefetch-step 15
```

观察到的客户端行为:

- 预取在第 15 步启动
- 预取推理时间约 `0.31s`
- elapsed ticks 为 `10`
- 交接索引为 `10`
- 服务端记录 `rtc_exec_steps=15`;首次预取使用 `rtc_prefix_steps=6`

## 7. 真机运行

仅在以下检查全部通过后才可去掉 `--dry-run`:

- 使用相同 checkpoint/stats 的离线 eval
- 本地合成 websocket 冒烟测试
- 如果有 raw 数据,本地 raw 数据集 loopback
- 连接好相机/状态/服务端的机器人客户端 dry run
- 预热后的服务端延迟在每个 24 步 chunk `0.8s` 以下且有充足余量

进行真机执行时,客户端仍会将 `action[:,14:78]` 量化到 FSQ levels,并向 WBC 发布
Protocol v4 tokens。FastWAM 服务端返回反归一化后的连续 SONIC 动作,不会对其做量化。

```bash
cd /path/to/GR00T-WholeBodyControl
export PROMPT="pick up the object and place it"

GR00T_ROOT=$PWD python g1_sonic_fastwam_client.py \
  --policy-host <server-host> \
  --policy-port 5000 \
  --prompt "$PROMPT"
```

进行实验性 RTC 真机测试时,使用相同的客户端命令并加上:

```bash
  --enable-rtc-prefetch \
  --rtc-prefetch-step 15
```

真机测试时请同时关注两侧:

- 服务端 `requests.jsonl`: `elapsed_s`、`boundary_fsq_l2`、`rtc_active`、`rtc_exec_steps`、
  `rtc_prefix_steps`
- 客户端日志: prefetch 起始步、elapsed ticks、交接索引、`ready_before_boundary`,以及 freeze ticks
