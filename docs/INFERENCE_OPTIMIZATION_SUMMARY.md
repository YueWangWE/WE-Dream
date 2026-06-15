# DreamZero 推理优化总结（速度 + 显存）

> 目标：在保证精度的前提下，**降低 16.48B DiT 的推理显存**（让模型能塞进 32GB），并尽量提速。
> 相关历史细节见 `[FLASHDREAMS_INFERENCE_OPTIMIZATION.md](./FLASHDREAMS_INFERENCE_OPTIMIZATION.md)` 与
> `[DEPLOY_5090_32GB.md](./DEPLOY_5090_32GB.md)`；本文是落地版总结。
>
> **⚠️ 历史记录说明（2026-06）**：下文提到的 **Triton RoPE 优化已实测确认无收益**（compute-bound 下
> ~3%，基本可忽略），相关代码（kernel 文件、casual_chunk 集成、benchmark 开关）**已全部从仓库移除**。
> 文中保留 RoPE 段落仅作历史记录，不代表当前代码状态。

---

## 0. 结论速览


| 改动                  | 对速度             | 对显存                           | 状态        |
| ------------------- | --------------- | ----------------------------- | --------- |
| Triton RoPE（opt-in） | ~3%，可忽略         | 无                             | 已集成，默认关   |
| Attention 后端 TE/FA2 | 二者无差异           | 无                             | TE（与生产一致） |
| **FP8 dynamic 量化**  | action_only 不提速 | **权重 33→16.8GB，peak 37→21GB** | **采用**    |


**当前选型：旧环境（torch 2.8 + TE 2.10 + torchao）+ FP8 dynamic 量化。**
量化是"能进 32GB 的入场券"，速度提升要靠其他手段（如去噪步数蒸馏，未做）。

---

## 1. 改动清单

### 1.1 Triton RoPE（opt-in，默认关）

- 新增 `groot/vla/model/dreamzero/modules/flashdreams_rope_kernel.py`（vendored FlashDreams 融合 RoPE kernel）。
- 在 `wan_video_dit_action_casual_chunk.py` 的 `causal_rope_action_apply` 加分发：
环境变量 `DREAMZERO_TRITON_ROPE=True` 时走 Triton kernel，否则走原 float64 polar 路径。
- **实测仅 ~3%**：RoPE 在 forward 占比太小，模型是 GEMM 主导 → 收益可忽略。
- ⚠️ 该 kernel **推理专用、无 autograd**，**训练绝不能开**（默认关，训练零影响）。

### 1.2 Attention 后端（TE / FA2）

- `wan2_1_attention.py`：把 TE import 的 `except` 从 `ModuleNotFoundError` 放宽到
`(ImportError, OSError)`，TE 动态链接失败时优雅回退 FA2（纯健壮性，不改数值）。
- 后端由环境变量 `ATTENTION_BACKEND` 决定（不设则默认 FA2）；生产 server 设 `TE`。
- **实测 TE 与 FA2 速度无差异**（模型非 attention-bound）。当前沿用 **TE**（与生产一致）。

### 1.3 FP8 dynamic 量化（核心：降显存）

**量化哪里**：只量化 `model.blocks`（40 个 transformer 块）里的 `nn.Linear`，即每块的
**q/k/v/o 投影 + FFN 线性层**（共 480 个），且 in/out 维都是 16 的倍数。
embedding / head / 各种 norm / RoPE / softmax **保持 bf16 不动**（小、不规则、敏感）。

**怎么量化**：用 `torchao` 的 `quantize_()`，配置
`Float8DynamicActivationFloat8WeightConfig`（**权重 + 激活都量化为 FP8 E4M3**，
动态算激活 scale），底层走 `torch._scaled_mm`（核心算子，**torch.compile 友好**，
能进 reduce-overhead cudagraph，不依赖 torchao cpp 扩展）。

```python
from torchao.quantization import quantize_, Float8DynamicActivationFloat8WeightConfig
def _filt(m, fqn):
    import torch.nn as nn
    return isinstance(m, nn.Linear) and m.in_features % 16 == 0 and m.out_features % 16 == 0
quantize_(model.blocks, Float8DynamicActivationFloat8WeightConfig(), filter_fn=_filt)
```

> 也支持 `Float8WeightOnlyConfig`（只量化权重、激活保 bf16）。但实测 weight-only 在
> action_only 上比 bf16 慢 ~2×（未融合 dequant 多搬数据），**故选 dynamic**。
> 顺带：DreamZero paper 的 NVFP4 方案也是"权重+激活"量化（非 weight-only），与 dynamic 同族。

---

## 2. 实测结果（H100，action_only，steady-state per-denoise-call）


| 方案              | 权重常驻         | 推理 peak      | per-call | 备注           |
| --------------- | ------------ | ------------ | -------- | ------------ |
| bf16            | 33.06 GB     | 37.16 GB     | 24.96 ms | 放不进 32GB     |
| **FP8 dynamic** | **16.83 GB** | **20.94 GB** | 28.13 ms | 显存减半，速度 -12% |
| FP8 weight_only | 16.84 GB     | 20.84 GB     | 48.38 ms | 慢 ~2×，弃用     |


（measurement 口径：`reset_peak_memory_stats()` 在 build+quantize+compile 之后调用，
峰值才反映真实推理 footprint，不被一次性 bf16 建模峰值污染。）

---

## 3. 关键结论

1. **显存目标达成**：FP8 把权重对半砍（33→16.8GB），peak 37→21GB，DiT 稳进 32GB，
  还留 ~11GB 给 T5/CLIP/VAE + KV cache。
2. **action_only 不靠量化提速**：M≈25，是 memory/launch-bound，低精度算力用不上。
  该结论在 torch2.8/TE 与 torch2.11/FA2 两套环境上一致验证。
3. **提速要走别的路**：去噪步数蒸馏 8→4 ≈ 2×（训练侧，未做）是最大杠杆。

---

## 4. 环境配置流程（当前采用：旧 `dreamzero`）

> 路径 `/mnt/beegfs/scratch/boqianli/envs/dreamzero`：
> torch 2.8.0+cu128 / TE 2.10.0 / torchao 0.17.0 / flash-attn 2.8.3 / CUDA 12.8。

```bash
# (0) 建环境
conda create -n dreamzero python=3.11 -y && conda activate dreamzero

# (1) 仓库依赖（带进 torch 2.8.0+cu128）
cd /mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128

# (2) flash-attn（torch2.8 有官方预编译 wheel）
MAX_JOBS=8 pip install --no-build-isolation flash-attn==2.8.3.post1

# (3) torchao（dynamic 走 torch._scaled_mm，PyPI 版即可；"Skipping cpp extensions" 警告无害）
pip install "torchao==0.17.0"

# (4) Transformer Engine —— 必须 pin 2.10.0（仓库 cudnn_attention.py 只适配到 TE 2.10 签名）
#     TE 从源码编译 torch 绑定，需要 cuDNN 头文件；cudnn.h 在 torch 自带的 pip 包里，
#     不在 /usr/local/cuda/include，必须用 CPATH 指过去，否则报 "fatal error: cudnn.h"。
CUDNN_DIR=$(python -c "import os,nvidia.cudnn as c; print(os.path.dirname(c.__file__))")
export CUDA_HOME=/usr/local/cuda-12.8
export CUDNN_PATH=$CUDNN_DIR
export CPATH=$CUDNN_DIR/include:$CPATH
export LIBRARY_PATH=$CUDNN_DIR/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDNN_DIR/lib:$LD_LIBRARY_PATH
export NVTE_FRAMEWORK=pytorch MAX_JOBS=16
pip install --no-build-isolation 'transformer_engine[pytorch]==2.10.0'

# (5) 确保 TE 运行时能找到 NVIDIA 库（否则 import 报 OSError）
#     conda activate.d hook：.../envs/dreamzero/etc/conda/activate.d/zzz_te_nvidia_ld.sh
```

跑 benchmark（dynamic + TE）：

```bash
python -u scripts/benchmark/benchmark_inference_speed.py --compile --fp8 --fp8-mode dynamic \
    --mode action_only --attention-backend TE
```

---

## 5. 适用范围

- **量化与 mode 无关**：normal（`_forward_blocks`）和 action_only（`_forward_action_only_blocks`）
**共用同一批 block 线性层**，量化一次两条路径都生效。benchmark 的 `--mode` 只选测哪条。
- normal 路径更偏 compute-bound，FP8 dynamic 在那里**可能真有加速**（待测 `--mode normal`）。
- **真实 server（`g1_sonic_server.py`）目前未接入量化**：需在加载 ckpt 后补 `quantize_(model.blocks, ...)`
那行才能用（见 §1.3）。H100 上"先建 bf16 再量化"可行；5090 需"量化加载"避免建模 OOM。

---

## 6. 后续 TODO

- [ ] KV cache 量化到 FP8（正交，省显存 + 缓存更多帧，精度损失小）。
- [ ] 测 normal 模式 + dynamic（看 compute-bound 路径是否真提速）。
- [ ] 把 dynamic 量化接进 `g1_sonic_server.py`（加 `--fp8` 开关）。
- [ ] 5090（SM120）实机：验证 fp8/FA2 在 sm_120 可用 + 整条 pipeline 显存 ≤ 32GB。
- [ ] （评估）DreamZero paper 的 ModelOpt NVFP4 mixed-precision 方案：4× 显存 + Blackwell 原生加速。


<br><br>

# ============================================================
# 第二部分：真实 server + open-loop client 上的量化落地（5090 场景）
# ============================================================

> 以上第一部分是在 **benchmark 脚本**（`benchmark_inference_speed.py`，仅 DiT）上做的探索与结论。
> 本部分起，所有改进都在**真实推理链路** `g1_sonic_server.py` + `g1_sonic_test_client.py` 上做，
> 直接模拟 5090（32GB）真实部署：测的是**整条 pipeline 的总显存**（DiT + T5 文本编码器 + VAE +
> CLIP），不再是 benchmark 里的 DiT-only。两部分相互独立。

## B0. 目标与方案总览

| 项 | 方案 |
|---|---|
| 量化对象 | DiT(`action_head.model.blocks`)里的 `nn.Linear`（q/k/v/o + cross-attn + ffn） |
| 后端 | **torchao**（`Float8DynamicActivationFloat8WeightConfig`，`_scaled_mm`），attention 用 **TE**（`ATTENTION_BACKEND=TE`）→ 即"TE + fp8"，与 benchmark 一致 |
| 精度流动 | 权重 fp8 + 激活动态 fp8 → fp8 GEMM（FP32 累加）→ bf16；**attention / KV cache / norm / embedding / head 全程 bf16** |
| 覆盖范围 | normal 与 action_only **共用同一套量化权重**，量化一次两条路都生效，可随时切换 |
| 控制方式 | server 参数 `--fp8`（+ `--fp8-mode {dynamic,weight_only}`），单一 bf16 ckpt 即可，不需要单独的 fp8 ckpt |

## B1. 关键约束与"分块加载量化"（解决 32GB 装不下）

**问题**：16.48B DiT 的 bf16 ≈ 33GB，已超 32GB。原始加载在 `sim_policy.py` 里是
"CPU 建骨架 → CPU load_state_dict → CPU 转 bf16 → `model.to(cuda)` 一次性搬上卡"，
**那次 `.to(cuda)` 的瞬时峰值就是完整 33GB bf16 → 在 5090 上直接 OOM**，根本来不及量化。

**两个实测确认的硬约束**（dreamzero 环境，torch 2.8 + torchao 0.17）：
1. torchao 的 C++ 扩展在 torch 2.8 下**不加载**，走纯 aten `_scaled_mm`（与 benchmark fp8 能跑一致）。
2. **torchao 的 fp8 量化只能在 CUDA 上做（要求 SM≥8.9），不能在 CPU 上量化** → 所以"先 CPU 量化再搬卡"不可行。

**结论方案：streaming 分块加载量化**（`groot/vla/model/dreamzero/modules/fp8_quantization.py`）：
逐个 block `.to(cuda)`（单块 bf16 ~0.4GB）→ 在 GPU 上 `quantize_` 成 fp8（bf16 释放）→ 留卡上，循环。
**GPU 峰值 = 已量化 fp8 blocks + 1 个临时 bf16 block**，永远不出现完整 33GB bf16。
量化在 `post_initialize()`（torch.compile）**之前**完成。

**已验证的安全点**：torchao 量化后调 `.to(torch.bfloat16)`（`post_initialize` 里那句）
**不会把 fp8 dequant 回 bf16、也不涨显存**（`Float8Tensor` 保留 `float8_e4m3fn` 存储，forward 数值零差异）。
所以分块量化后让原有 `post_initialize` 照常跑即可。

## B2. 代码改动

| 文件 | 改动 |
|---|---|
| `groot/vla/model/dreamzero/modules/fp8_quantization.py` | **新增**。`quantize_dit_fp8_streaming(dit_model, device, mode)`：分块 GPU 量化 DiT blocks，打印 quant 数量 + load 峰值。 |
| `groot/vla/model/n1_5/sim_policy.py` | `GrootSimPolicy.__init__` 加 `quantize: str\|None`；在 `.to(device)` **之前**、`post_initialize()` 之前调用 streaming 量化（仅非 lazy_load）。 |
| `scripts/serve/g1_sonic_server.py` | 加 `--fp8` / `--fp8-mode`；传 `quantize=` 给 `GrootSimPolicy`；新增 `_gpu_mem_str()` 真实总显存监控，在 **load 后 / warmup 后(峰值) / 每次 infer**（标注 normal vs action_only）打印 `alloc/peak/reserved`。`ATTENTION_BACKEND=TE` 本就已设。 |

## B3. 监控

- **速度**：client 自带（每个 chunk 打印 `time`），server 侧也有原有计时。
- **精度损失**：client 自带 L1 / MSE（逐 chunk + overall + 分量 hand/neck/token），对比量化前后即可。
- **显存**：server 新增日志，**真实总占用**（区别于 benchmark 只测 DiT）。看 `[mem]...after warmup (real total peak)` 与每次 infer 的 `peak`。

## B4. 运行（bf16 基线 vs fp8）

```bash
# 终端 A：起 server（先 bf16 基线，不加 --fp8）
python -m torch.distributed.run --standalone --nproc_per_node=1 \
    scripts/serve/g1_sonic_server.py --port 5000 \
    --model-path <ckpt>
# fp8：加 --fp8 [--fp8-mode dynamic|weight_only]
#    ... scripts/serve/g1_sonic_server.py --port 5000 --fp8 --fp8-mode dynamic --model-path <ckpt>

# 终端 B：open-loop client（normal 与 action_only 各跑一遍）
python scripts/serve/g1_sonic_test_client.py --port 5000 \
    --video-dir <...>/observation.images.head --video-name episode_000000.mp4 \
    --num-chunks 20 --prompt "pour water"
# action_only：加 --action-only
```

对比维度：① server 的 `peak` 显存（bf16 vs fp8，应从 ~载满降到留出余量）；
② client 的 overall L1/MSE（量化精度损失）；③ client 每步耗时（速度）。

### B4.1 单节点实操（本集群：后台 server + 前台 client，无法开第二个窗口时）

集群上 GPU 交互节点常无法直接 ssh / 直连要密码 / `srun --pty` 嵌套易卡，最稳的是**在同一个
shell 里把 server 放后台、client 跑前台**（两者通过 `localhost:5000` 通信）。封装好的脚本：
`scripts/serve/run_g1_sonic_server_bf16.sh` 与 `run_g1_sonic_server_fp8.sh`（含本集群的
cache/offline/cuda-stub env，knobs：`PORT/GPU/MODEL_PATH`，fp8 另有 `FP8_MODE`）。

```bash
cd /mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private

# (1) 后台起 server —— bf16 基线
nohup bash scripts/serve/run_g1_sonic_server_bf16.sh \
    > /mnt/beegfs/scratch/boqianli/server_bf16.log 2>&1 &
#    fp8: nohup bash scripts/serve/run_g1_sonic_server_fp8.sh > /mnt/beegfs/scratch/boqianli/server_fp8.log 2>&1 &

# (2) 等 server 就绪（出现 "Starting G1 Sonic server on port 5000" + warmup 跑完）
tail -f /mnt/beegfs/scratch/boqianli/server_bf16.log     # 就绪后 Ctrl-C 退出 tail（不影响后台 server）
#    fp8: tail -f /mnt/beegfs/scratch/boqianli/server_fp8.log

# (3) 前台跑 client —— client 不用 GPU（纯 cv2+numpy+websocket），不会和 server 抢卡，
#     CUDA_VISIBLE_DEVICES 设不设都行；设空最干净。
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/serve/g1_sonic_test_client.py \
    --host localhost --port 5000 \
    --video-dir /mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private/data/g1_sonic_lerobot_throw_trash/videos/chunk-000/observation.images.head \
    --video-name episode_000000.mp4 \
    --num-chunks 200 \
    --prompt "pick the white toy and turn left and walk and throw it into the trash can" \
    --action-only \
    --include-neck

# (4) 看显存：另开 watch 或直接看 server 日志里的 [mem] 行
grep "\[mem\]" /mnt/beegfs/scratch/boqianli/server_bf16.log | tail
# (5) 换 fp8 重测前，先停掉旧 server：
#     pkill -f g1_sonic_server.py   （或记下 nohup 的 PID kill 掉）
```

> client **不需要 GPU**：`g1_sonic_test_client.py` / `policy_client.py` 都不 import torch，
> 仅通过 websocket 发图像/状态、收 action，所以和 server 同卡无冲突。

## B5. 本部分 Roadmap（用户计划 1–8）

- [x] 1. 从 ckpt"量化加载"避免 bf16 OOM → **streaming 分块 GPU 量化**（结论：不需要单独离线脚本，单 ckpt + `--fp8` 开关即可）。
- [x] 4. 把 quantize 接进真实 inference 流程，由 server 参数控制；normal/action_only 共用。
- [x] 6. 沿用 benchmark 的 TE + fp8（server 已 `ATTENTION_BACKEND=TE`）。
- [ ] 2/3. 用 client 的 L1/MSE 看量化精度损失 + server 显存日志看真实总占用（待跑）。
- [ ] 7. 之后试 int8（在以上跑通后）。
- [ ] 8.（本章节即文档落地，持续更新结果）。

## B6. 实测结果（server + open-loop client，持续更新）

环境：H100-node7（80GB），ckpt = `dreamzero_g1_sonic_throw_trash_wan/checkpoint-14500`，
`--include-neck`，client `--action-only --num-chunks 200`，prompt = "pick the white toy ...
throw it into the trash can"，episode_000000。**显存为真实总占用**（DiT + T5 + VAE + CLIP +
激活 + KV，单卡单进程），`peak` 是 warmup 之后 reset、serving 阶段的高水位。

| 配置 | Overall MSE | Overall L1 | hand L1 | neck L1 | token L1 | serving alloc | **peak(allocated)** | reserved |
|---|---|---|---|---|---|---|---|---|
| **bf16 baseline**（action_only） | 0.000655 | 0.011107 | 0.006533 | 0.020679 | 0.011809 | ~47–48 GB | **48.09 GB** | 52.82 GB |
| **bf16 baseline**（normal） | 0.000651 | 0.011034 | 0.006677 | 0.020322 | 0.011697 | ~47–49 GB | **49.35 GB** | 53.91 GB |
| **fp8 dynamic**（action_only） | 0.000658 | 0.011232 | 0.006629 | 0.019990 | 0.011966 | ~31–32 GB | **31.88 GB** | 37.36 GB |
| **fp8 dynamic**（normal） | 0.000659 | 0.011205 | 0.006736 | 0.019733 | 0.011916 | ~31–33 GB | **33.15 GB** | 38.37 GB |

> **fp8 加载（streaming 分块量化）**：`480 个 Linear / 40 blocks` 量化为 fp8，DiT 常驻 33→**16.82GB**，
> 整个**加载峰值仅 17.22GB**（从未出现 33GB bf16）→ 证明分块量化避免 OOM 的设计成立。
> 加载完整模型后 alloc=29.73GB（16.82 fp8 DiT + ~13GB bf16 的 T5/VAE/CLIP）。
>
> **fp8 vs bf16（action_only）**：① 精度几乎无损（L1 0.01111→0.01123，+1%；MSE 0.000655→0.000658）；
> ② peak(allocated) **48.09→31.88GB（−16.2GB）**、reserved 52.82→37.36GB（−15.5GB）；
> ③ 速度持平甚至略快（见 B6.1）。

> 注：bf16 真实总占用 **~48GB(peak) / 52.8GB(reserved)** —— 在 H100 上跑得动，但 **5090(32GB) 装不下**，
> 这正是要靠 fp8 把 DiT 33→16.5GB 砍下来的原因。L1/MSE 是 **预测 vs GT 动作**（模型本身精度），
> fp8 行跑出来后与本行对比即可量化"量化带来的精度损失"。

### B6.1 耗时（两个口径：client 端 / server 端分步）

- **client 端**（含 websocket 往返）：每次 infer 的 `time`。
- **server 端**（`Time taken: ...` 日志）：单次 forward 的 Total + 分步（Text Encoder / Image
  Encoder / VAE / KV Cache Creation / **Diffusion** / Scheduler）。Diffusion = DiT 8 步去噪，是大头。

| 配置 | client/次 | server Total | Diffusion | KV创建 | ImageEnc | TextEnc | VAE | Scheduler |
|---|---|---|---|---|---|---|---|---|
| **bf16**（action_only, 稳态） | ~0.25–0.29 s | ~0.23–0.26 s | **0.16–0.19 s** | 0.02–0.03 s | 0–0.06 s | ~0.01 s | 0–0.02 s | ~0 s |
| **bf16**（normal, 稳态） | ~0.71–0.78 s | ~0.69–0.75 s | **0.58–0.64 s** | 0.05–0.07 s | 0–0.06 s | ~0.02 s | 0–0.02 s | ~0 s |
| **fp8 dynamic**（action_only） | ~0.23–0.27 s | ~0.20–0.23 s | **0.14–0.17 s** | 0.02–0.03 s | 0–0.06 s | ~0.01 s | 0–0.02 s | ~0 s |
| **fp8 dynamic**（normal） | ~0.60–0.67 s | ~0.57–0.64 s | **0.47–0.53 s** | 0.05–0.07 s | 0–0.06 s | ~0.02 s | 0–0.02 s | ~0 s |

> 瓶颈是 **Diffusion（DiT 去噪 8 步）**：action_only 占 server Total 的 ~70%、normal 占 ~85%。
> **normal ≈ action_only 的 3.5×**（Diffusion 0.61 vs 0.17s）——因为 normal 还要去噪 video token
> 且带 CFG 2 passes，这也是部署用 action_only 的原因。两种模式 loss 几乎一致（同一套权重）。
> **fp8 实测加速随 M 增大而显现**：action_only（M≈25，访存/launch 受限）Total 0.21 vs 0.24s 基本持平；
> 而 normal（video token，M 大、偏 compute-bound）Total **0.60 vs 0.72s（≈ −17%）**、Diffusion
> 0.50 vs 0.61s ——这里 fp8 GEMM 的算力优势才真正吃到。两种模式 loss 与 bf16 几乎一致（同一套权重）。

### B6.2 能进 32GB（5090）吗？—— allocated vs reserved

fp8 action_only 实测：**peak(allocated)=31.88GB，reserved=37.36GB**。这俩要分开看：

- **allocated（活跃张量峰值 31.88GB）**：真正在用的显存，已 < 32GB ✓。fp8 把 DiT 从 33→16.8GB
  砍掉 ~16GB，这是它进 32G 的根本原因。
- **reserved（caching allocator 向驱动预留 37.36GB）**：这才是物理上真正从卡里拿走的量。
  **reserved > 32GB，所以现在还塞不进 32G 卡**（会 OOM）。

reserved 比 allocated 高 5.5GB 的原因有两个，都可消除：
1. **warmup 用了 `both`**：normal 模式 warmup 峰值 alloc 冲到 35.58GB，预留池一旦撑大就不还。
   → 真部署只跑 action_only 时，用 `--warmup-mode action_only` 可避免 normal 把预留池撑大。
2. **碎片化**：AR rollout 里 KV/激活有多种 shape，caching allocator 留了一堆大小不一、复用不上的块。
   → 设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 让 reserved 贴近 allocated。

> **normal 模式更紧张**：fp8 normal peak(allocated)=**33.15GB 已 > 32GB**、reserved=38.37GB，
> 即使活跃显存也超了 → 32G 卡上部署只能走 **action_only**；normal 想进 32G 还得叠加下面第 2、3 条。

**下一步要让它真正进 32G**（按收益排序）：
1. `--warmup-mode action_only` + `expandable_segments:True`（零成本，预计 reserved 直接降到 ~32–33GB 附近）；
2. KV cache 走 fp8（B5 路线 A），进一步压 allocated；
3. T5/CLIP 文本塔也量化（目前仍 bf16，占 ~13GB 的大头）。