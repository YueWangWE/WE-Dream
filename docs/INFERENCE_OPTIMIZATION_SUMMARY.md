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

# ============================================================

# 第二部分：真实 server + open-loop client 上的量化落地（5090 场景）

# ============================================================

> 以上第一部分是在 **benchmark 脚本**（`benchmark_inference_speed.py`，仅 DiT）上做的探索与结论。
> 本部分起，所有改进都在**真实推理链路** `g1_sonic_server.py` + `g1_sonic_test_client.py` 上做，
> 直接模拟 5090（32GB）真实部署：测的是**整条 pipeline 的总显存**（DiT + T5 文本编码器 + VAE +
> CLIP），不再是 benchmark 里的 DiT-only。两部分相互独立。

## B0. 目标与方案总览


| 项    | 方案                                                                                                                                           |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| 量化对象 | DiT(`action_head.model.blocks`)里的 `nn.Linear`（q/k/v/o + cross-attn + ffn）                                                                    |
| 后端   | **torchao**（`Float8DynamicActivationFloat8WeightConfig`，`_scaled_mm`），attention 用 **TE**（`ATTENTION_BACKEND=TE`）→ 即"TE + fp8"，与 benchmark 一致 |
| 精度流动 | 权重 fp8 + 激活动态 fp8 → fp8 GEMM（FP32 累加）→ bf16；**attention / KV cache / norm / embedding / head 全程 bf16**                                       |
| 覆盖范围 | normal 与 action_only **共用同一套量化权重**，量化一次两条路都生效，可随时切换                                                                                          |
| 控制方式 | server 参数 `--fp8`（+ `--fp8-mode {dynamic,weight_only}`），单一 bf16 ckpt 即可，不需要单独的 fp8 ckpt                                                      |


## B1. 关键约束与"分块加载量化"（解决 32GB 装不下）

**问题**：16.48B DiT 的 bf16 ≈ 33GB，已超 32GB。原始加载在 `sim_policy.py` 里是
"CPU 建骨架 → CPU load_state_dict → CPU 转 bf16 → `model.to(cuda)` 一次性搬上卡"，
**那次 `.to(cuda)` 的瞬时峰值就是完整 33GB bf16 → 在 5090 上直接 OOM**，根本来不及量化。

**两个实测确认的硬约束**（dreamzero 环境，torch 2.8 + torchao 0.17）：

1. torchao 的 C++ 扩展在 torch 2.8 下**不加载**，走纯 aten `_scaled_mm`（与 benchmark fp8 能跑一致）。
2. **torchao 的 fp8 量化只能在 CUDA 上做（要求 SM≥8.9），不能在 CPU 上量化** → 所以"先 CPU 量化再搬卡"不可行。

**结论方案：streaming 分块加载量化**（`groot/vla/model/dreamzero/modules/fp8_quantization.py`）：
逐个 block `.to(cuda)`（单块 bf16 ~0.4GB）→ 在 GPU 上 `quantize`_ 成 fp8（bf16 释放）→ 留卡上，循环。
**GPU 峰值 = 已量化 fp8 blocks + 1 个临时 bf16 block**，永远不出现完整 33GB bf16。
量化在 `post_initialize()`（torch.compile）**之前**完成。

**已验证的安全点**：torchao 量化后调 `.to(torch.bfloat16)`（`post_initialize` 里那句）
**不会把 fp8 dequant 回 bf16、也不涨显存**（`Float8Tensor` 保留 `float8_e4m3fn` 存储，forward 数值零差异）。
所以分块量化后让原有 `post_initialize` 照常跑即可。

## B2. 代码改动


| 文件                                                                                                                                                                            | 改动                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `groot/vla/model/dreamzero/modules/fp8_quantization.py`                                                                                                                       | **新增**。`quantize_dit_streaming(module, device, mode, label)`：对任意带 `.blocks` 的模块（DiT 或 T5）分块 GPU 量化，打印 quant 数量 + load 峰值。`mode` 支持 fp8 `dynamic`/`weight_only`（int8/int4 也在，但主线只用 fp8）。`quantize_dit_fp8_streaming` 保留为别名。                                                                                                                                                                                                                                     |
| `groot/vla/model/n1_5/sim_policy.py`                                                                                                                                          | `GrootSimPolicy.__init`__ 加 `quantize` / `quantize_text_encoder: str                                                                                                                                                                                                                                                                                                                                                                                           |
| `scripts/serve/g1_sonic_server.py`                                                                                                                                            | 加 `--fp8` / `--fp8-mode` / `--fp8-text-encoder`（T5 weight-only）；传 `quantize=` / `quantize_text_encoder=` 给 `GrootSimPolicy`；新增 `_gpu_mem_str()` 真实总显存监控，在 **load 后 / warmup 后(峰值) / 每次 infer**（标注 normal vs action_only）打印 `alloc/peak/reserved`。`ATTENTION_BACKEND=TE` 本就已设。                                                                                                                                                                                  |
| **KV cache fp8（self-attn）**：`wan_video_dit_action_casual_chunk.py` + `wan_flow_matching_action_tf.py` + `sim_policy.py` + `g1_sonic_server.py` + `run_g1_sonic_server_fp8.sh` | `wan_video_dit_action_casual_chunk.py`：加 `quantize_kv_fp8_per_head` / `dequant_kv_fp8` helper；`CausalWanSelfAttention` 加 `fp8_kv_cache` 开关，推理分支读时 dequant、写时 **整窗 per-head 重量化为 `(fp8数据, scale)` 元组**（返回元数不变，不波及训练 / 编译签名）。`wan_flow_matching_action_tf.py`：`_create_kv_caches` fp8 时产出空元组、持久化处 clone 元组。`sim_policy.py`：加 `quantize_kv_cache`，**编译前**给 action_head 及各 self_attn 置 flag。server 加 `--fp8-kv-cache`、脚本加 `FP8_KV=1`。**仅自注意力，交叉注意力 cache 仍 bf16**。 |
| `groot/vla/model/dreamzero/base_vla.py` | **流式加载，降低主机内存(RAM)加载峰值（5090 真机部署必需）**。`from_pretrained` 原本"把所有 shard 读进一个完整 `state_dict`（~43GB）→ 一次性 `load_state_dict` copy 进 fp32 骨架（~66GB）"，两者并存峰值 ~109GB+；H100 节点几百 GB RAM 无感，但 **64GB 内存的 5090 主机加载即被 OOM 杀**（注意：这是**主机内存**问题，与 GPU 的 32GB 显存无关，fp8 streaming 量化省的是显存）。改为**逐 shard `load_state_dict(..., assign=True)` 后即时 `del`+`gc`**：`assign` 用 checkpoint 的 bf16 张量**直接替换**骨架参数（而非 copy 进 fp32），每个 shard 用完即释放，DiT 边加载边从 fp32 缩成 bf16，峰值降到 ~86GB。**数值与原 copy 路径完全一致**（同一份 checkpoint 权重；`eval_bf16=true` 下两条路最终都转 bf16）。**只改推理用的 `from_pretrained`；训练走 `from_pretrained_for_tuning`，未改动、零影响。** |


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

### B4.2 当前改动：T5 文本编码器量化（额外显存压缩开关）

**为什么加**：fp8 只量化了 DiT（33→16.8GB），但 T5 文本编码器（umT5-xxl，~11.4GB bf16）仍是 bf16，
导致 fp8 normal 的 peak 仍 33.15GB > 32GB。T5 每次推理只跑一次、非瓶颈，所以把它的权重也量化成
**fp8 weight-only**（权重 fp8、激活 bf16）——纯省显存，对精度扰动最小，目标是让 **normal 也进 32GB**。
实现复用 DiT 那套 streaming 分块量化（`quantize_dit_streaming` 对 `text_encoder.blocks`，逐块上卡转 fp8，
不出现整模 bf16 尖峰）。

**理论收益 ~4.6GB**（不是整模减半）：T5 的 24 个 block 的 Linear（~~9.3GB）→ fp8 ~4.65GB；但
**词嵌入 `token_embedding`（256384×4096，~~2.1GB）是 `nn.Embedding`、不在 `nn.Linear` 过滤范围，默认保持 bf16**。
故 T5 ~~11.4→~~6.7GB，省 ~~4.6GB → normal serving peak 预计 33.15→~~28.5GB，仍进 32G（余量比想象的小）。

**token_embedding int8 量化（额外开关 `FP8_EMB=1`）**：上面那块没量化的 `token_embedding`（~2.1GB bf16）
也可以压——它是查找表（无 GEMM），用 **per-row int8 weight-only**（每个 token 一个 scale，查表后 dequant 回 bf16），
省 ~1GB。选 int8 而非 fp8：embedding 需要精度、不需要大动态范围，int8（8-bit + per-row scale）比 fp8 E4M3
（3 位尾数）保得更准。实现见 `Int8WeightOnlyEmbedding` / `quantize_embedding_int8`（在 CPU 上量化，避免 GPU 上
出现该表的 fp32 临时拷贝）。⚠️ embedding 是最上游层，误差会向下传导，**务必看 client L1/MSE 确认无损**。

**怎么开关**（都是叠加在 fp8 之上的“增额”开关，独立于 `--fp8-mode`，可单开也可叠加）：

```bash
# 默认关闭（只量化 DiT，行为同以前的 fp8）：
bash scripts/serve/run_g1_sonic_server_fp8.sh

# 打开 T5 block 量化（fp8 weight-only，~4.6GB）：FP8_T5=1
FP8_T5=1 bash scripts/serve/run_g1_sonic_server_fp8.sh

# 再叠加 token_embedding int8（额外 ~1GB）：FP8_EMB=1
FP8_T5=1 FP8_EMB=1 bash scripts/serve/run_g1_sonic_server_fp8.sh

# 再叠加自注意力 KV cache fp8（per-head scale，给 normal 留余量）：FP8_KV=1
FP8_T5=1 FP8_EMB=1 FP8_KV=1 bash scripts/serve/run_g1_sonic_server_fp8.sh

# 直接调 server 时：加 --fp8-text-encoder / --fp8-token-embedding / --fp8-kv-cache（需配合 --fp8）
python ... g1_sonic_server.py --fp8 --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding --fp8-kv-cache ...
```

开 `FP8_T5` 后 server 日志出现**两行** `streaming-quantized`（`40 DiT blocks` + `24 T5 blocks`）；
再开 `FP8_EMB` 还会多一行 `int8-quantized T5.token_embedding ... 2.10GB bf16 -> ~1.05GB int8`。
`after model load` 从 fp8-only 的 29.73GB → +T5 的 ~25GB → +emb 的 ~24GB。**关闭 = 不传对应开关**，对已有结果零影响。

**完整命令（fp8 + T5 fp8 + token_embedding int8 + 模拟 32GB 卡，后台 server + 前台 client，本集群）**：

`MAX_GPU_GB=32` 把本进程显存硬上限设成 32GB（`torch.cuda.set_per_process_memory_fraction`，按 **GiB** + 动态扣
CUDA context，使 `pool + ctx = 32 GiB`），在这台 80GB H100 上**真实模拟 5090(32GB)**：跑完不 OOM ⇔ 能在 32GB 卡上跑。
需在**独占卡**上测（否则别人的占用会被算进 ctx）。

> 注意：**不要**用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`——它与 inductor 的 cudagraph trees
> 不兼容（torch 2.8 下 warmup 必崩：`Expected curr_block->next == nullptr ...`）。

```bash
cd /mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private

# (1) 后台起 server：FP8_T5=1 开 T5 量化；FP8_EMB=1 开 token_embedding int8；
#     FP8_KV=1 开自注意力 fp8 KV cache；MAX_GPU_GB=32 模拟 5090
FP8_T5=1 FP8_EMB=1 FP8_KV=1 MAX_GPU_GB=32 \
  nohup bash scripts/serve/run_g1_sonic_server_fp8.sh \
  > /mnt/beegfs/scratch/boqianli/server_fp8_t5_emb_kv_cap32.log 2>&1 &
tail -f /mnt/beegfs/scratch/boqianli/server_fp8_t5_emb_kv_cap32.log   # 等 warmup 跑完（不 OOM 即说明能进 32G）

# (2) 前台 client：action_only 与 normal 各跑一遍（client 不吃 GPU，CUDA_VISIBLE_DEVICES="" 即可）
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/serve/g1_sonic_test_client.py \
    --host localhost --port 5000 \
    --video-dir ./data/g1_sonic_lerobot_throw_trash/videos/chunk-000/observation.images.head \
    --video-name episode_000000.mp4 --num-chunks 200 \
    --prompt "pick the white toy and turn left and walk and throw it into the trash can" \
    --include-neck --action-only          # normal：去掉 --action-only 再跑一遍

# (3) 看显存：重点确认 [normal]/[action_only] 在 32GB 上限下没 OOM、reserved < 32GB
grep -a "simulating\|int8-quantized\|streaming-quantized\|KV cache enabled\|after model load\|after warmup\|\[mem\]" \
  /mnt/beegfs/scratch/boqianli/server_fp8_t5_emb_kv_cap32.log | tail -20

# (4) 停 server：
pkill -f g1_sonic_server.py
```

> `FP8_T5`→`--fp8-text-encoder`，`FP8_EMB`→`--fp8-token-embedding`，`FP8_KV`→`--fp8-kv-cache`，`MAX_GPU_GB`→`--max-gpu-gb 32`。
> 去掉任一开关即回到对应上一版（各开关独立可叠加，关闭对已有结果零影响）。
> 目标：在 32GB 上限下两种 mode 都跑通且不 OOM → 正式坐实"可跑在 5090 (32GB)"。

## B5. 本部分 Roadmap（用户计划 1–8）

- [x] 1. 从 ckpt"量化加载"避免 bf16 OOM → **streaming 分块 GPU 量化**（结论：不需要单独离线脚本，单 ckpt + `--fp8` 开关即可）。
- [x] 4. 把 quantize 接进真实 inference 流程，由 server 参数控制；normal/action_only 共用。
- [x] 6. 沿用 benchmark 的 TE + fp8（server 已 `ATTENTION_BACKEND=TE`）。
- [x] 2/3. 用 client 的 L1/MSE 看量化精度损失 + server 显存日志看真实总占用（fp8 已跑，见 B6）。
- [x] 8.（本章节即文档落地，持续更新结果）。
- [ ] 9. **显存进一步压缩，让 normal 也进 32GB**（当前 fp8 normal peak 33.15GB > 32GB）：
  - **T5 文本编码器量化**：T5（umT5-xxl，~~11.4GB bf16）是 DiT 之外的最大块。它每次推理只跑一次、非瓶颈，所以用 **fp8 weight-only**（纯省显存、对精度扰动最小）。注意词嵌入（~~2.1GB，`nn.Embedding`）不量化，实际省 ~4.6GB → normal serving peak 预计 ~28.5GB，两种 mode 都能进 32G。
  - 用 `--max-gpu-gb 32`（脚本 `MAX_GPU_GB=32`）把进程显存卡到 32GB，在 H100 上真实验证能否进 5090。
- [x] 10. **KV cache fp8（self-attn，per-head scale）**：`--fp8-kv-cache`（脚本 `FP8_KV=1`）。给 normal 留更多安全余量。
  两种 mode 已验证：reserved action_only −2.0GB / **normal −3.0GB（余量 1.2→~4 GiB，从贴上沿脱险）**，精度零损失、编译图零报错；
  代价 normal 慢 ~7%（dequant/requant 额外访存，纯省显存不提速），action_only 几乎不受影响。

> **量化方案选型结论**：H100 当前栈下 **fp8 dynamic 是精度/速度/显存的最佳平衡**（L1 几乎无损、normal 提速、省 16GB）。int8 = 同为 8-bit 无额外收益；int4 weight-only 省显存但 GEMM 无 4-bit 算力、kernel 不匹配导致严重变慢；fp4 才是 4-bit 的正确形态（W4A4 + 微缩放 + 真算力），但需 Blackwell（5090）硬件 + 新软件栈，留作上 5090 后的实验。故主线锁定 **fp8 + T5 量化**降显存。

## B6. 实测结果（server + open-loop client，持续更新）

环境：H100-node7（80GB），ckpt = `dreamzero_g1_sonic_throw_trash_wan/checkpoint-14500`，
`--include-neck`，client `--action-only --num-chunks 200`，prompt = "pick the white toy ...
throw it into the trash can"，episode_000000。**显存为真实总占用**（DiT + T5 + VAE + CLIP +
激活 + KV，单卡单进程），`peak` 是 warmup 之后 reset、serving 阶段的高水位。


| 配置                                                               | Overall MSE | Overall L1 | hand L1  | neck L1  | token L1 | serving alloc | **peak(allocated)** | reserved |
| ---------------------------------------------------------------- | ----------- | ---------- | -------- | -------- | -------- | ------------- | ------------------- | -------- |
| **bf16 baseline**（action_only）                                   | 0.000655    | 0.011107   | 0.006533 | 0.020679 | 0.011809 | ~47–48 GB     | **48.09 GB**        | 52.82 GB |
| **bf16 baseline**（normal）                                        | 0.000651    | 0.011034   | 0.006677 | 0.020322 | 0.011697 | ~47–49 GB     | **49.35 GB**        | 53.91 GB |
| **fp8 dynamic**（action_only）                                     | 0.000658    | 0.011232   | 0.006629 | 0.019990 | 0.011966 | ~31–32 GB     | **31.88 GB**        | 37.36 GB |
| **fp8 dynamic**（normal）                                          | 0.000659    | 0.011205   | 0.006736 | 0.019733 | 0.011916 | ~31–33 GB     | **33.15 GB**        | 38.37 GB |
| **fp8 + T5 fp8(weight only)**（action_only）                       | 0.000659    | 0.011251   | 0.006594 | 0.020000 | 0.011996 | ~26–27 GB     | **27.29 GB**        | 32.46 GB |
| **fp8 + T5 fp8(weight only)**（normal）                            | 0.000655    | 0.011164   | 0.006733 | 0.019779 | 0.011864 | ~26–29 GB     | **28.56 GB**        | 33.57 GB |
| **fp8 + T5 fp8(weight only) · 模拟32G卡**（action_only）              | 0.000661    | 0.011265   | 0.006533 | 0.020123 | 0.012023 | ~26–27 GB     | **27.29 GB**        | 32.49 GB |
| **fp8 + T5 fp8(weight only) · 模拟32G卡**（normal）                   | 0.000658    | 0.011195   | 0.006681 | 0.019678 | 0.011917 | ~26–29 GB     | **28.56 GB**        | 33.60 GB |
| **fp8(dyn,TE)+T5fp8(weight only)+emb int8 · 模拟32G**（action_only） | 0.000659    | 0.011239   | 0.006547 | 0.020092 | 0.011989 | ~25–26 GB     | **26.24 GB**        | 31.42 GB |
| **fp8(dyn,TE)+T5fp8(weight only)+emb int8 · 模拟32G**（normal）      | 0.000656    | 0.011161   | 0.006705 | 0.019703 | 0.011869 | ~25–27 GB     | **27.51 GB**        | 32.53 GB |
| **+KV cache fp8（self-attn, per-head）· 模拟32G**（action_only）       | 0.000661    | 0.011277   | 0.006695 | 0.020019 | 0.012007 | ~25–26 GB     | **25.79 GB**        | 29.38 GB |
| **+KV cache fp8（self-attn, per-head）· 模拟32G**（normal）            | 0.000659    | 0.011211   | 0.006904 | 0.019526 | 0.011893 | ~25–26 GB     | **26.32 GB**        | 29.54 GB |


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

> **+ T5 fp8（weight-only）实测（action_only）**：T5 量化 `168 Linear / 24 blocks`，常驻 16.82→**23.56GB**
> （T5 fp8 加 ~6.7GB，含 ~2GB 没量化的 token embedding）。**精度零损失**（L1 0.011232→0.011251，
> 与未量化 T5 几乎相同；T5 只动权重不动激活）；**速度持平**（Text Encoder 仍 ~0.02s，非瓶颈）。
> **显存再降 ~4.6GB**：after model load 29.73→**25.14GB**，serving peak 31.88→**27.29GB**，
> reserved 37.36→**32.46GB**。

> **⚠️ 单位坑（重要）**：上表 `alloc/peak/reserved` 列是 server `_gpu_mem_str()` 打的 **十进制 GB**（`/1e9`），
> 而 GPU 物理显存（"32GB" 5090）是 **二进制 GiB**（`32×1024³ B = 34.36 十进制 GB`）。所以**不能**直接拿
> reserved 的"32.46GB"去比"32"——换算成 GiB 是 **30.23 GiB**，本来就 < 32 GiB 卡。之前"只差 0.46GB
> 进不去"是单位比错了。下面 `--max-gpu-gb 32`（按 GiB + 扣 context）实测直接坐实。

> **✅ 模拟 32GB 卡实测（两种 mode 都跑通，已坐实能进 5090）**：用 `--max-gpu-gb 32` 在 H100 上把
> 「PyTorch 池 + CUDA context」硬卡到 **32 GiB**（日志：`ctx=0.51 GiB + pool=31.49 GiB = 32 GiB`，即真实
> 模拟一张 32GB 卡）。**warmup（both 两种模式都编译）+ action_only + normal serving 全程零 OOM**，各连续服务 45+ chunk：
>
> - **warmup-both 峰值** 30.99GB=**28.86 GiB**（余 ~3 GiB）。
> - **action_only** serving reserved 32.49GB=**30.26 GiB**（+ctx≈30.8 GiB，**余 ~1.2 GiB**，稳）。
> - **normal** serving reserved 33.60GB=**31.29 GiB**（+ctx≈31.8 GiB，**仅余 ~0.2 GiB，贴上沿**）。
>
> **精度与不卡显存时一致**（action_only L1 0.011251→0.011265；normal 0.011164→0.011195，均 <0.3% 噪声；
> cap 只影响 allocator、不改数值）。**耗时一致**（action_only ~~0.25s，normal ~0.65s/chunk）。
> → **两种 mode 都确认能跑在 32GB 5090（含 warmup-both）；但 normal 余量极薄（~~0.2 GiB）**，真机 context/workspace
> 若比这里量到的 0.51 GiB 大，normal 有 OOM 风险 → 建议上 **KV cache fp8** 给 normal 留安全余量（见 B6.2）。

> **+ token_embedding int8 实测（action_only）**：T5 的 `token_embedding`（256384×4096）从 2.10GB bf16 →
> **1.05GB int8（per-row weight-only），省 ~1.05GB，精度零损失**（L1 0.011265→0.011239，反而略低，纯噪声；
> embedding 只改存储、查表后 dequant 回 bf16）。各打点整体下移 ~1GB：after load **25.14→24.09GB**、
> warmup-both 峰值 30.99→**29.94GB**、serving peak 27.29→**26.24GB**、reserved 32.49→**31.42GB（=29.26 GiB，
> +ctx≈29.8 GiB，余量从 ~1.2 → ~2.2 GiB，action_only 更稳）**。32GiB cap 下零 OOM。

> **+ token_embedding int8 实测（normal，关键收益）**：精度零损失（L1 0.011195→0.011161）、耗时一致（~0.62s）。
> 显存 serving peak 28.56→**27.51GB**、**reserved 33.60→32.53GB = 30.29 GiB**（+ctx≈30.8 GiB）。
> **normal 在 32GiB 卡上的余量从 ~0.2 → ~1.2 GiB** —— 这 ~1GB 直接把 normal 从"贴上沿危险"拉回安全区，
> 和 action_only 同级。两种 mode 现在都在 32GiB cap 下零 OOM 且留有 ~1.2GiB 余量。

> **+ KV cache fp8（self-attn，per-head scale）实测（action_only）**：把自注意力 KV cache 从 bf16 改为
> **fp8 E4M3（每 head 一个 scale，整窗每步重量化）存储，attention 前 dequant 回 bf16**（交叉注意力 cache 仍 bf16）。
> **精度零损失**（L1 0.011239→0.011277、MSE 0.000659→0.000661，<0.3% 噪声；per-head scale + 整窗重量化把
> KV 复用的累积误差压住了）；**耗时持平**（稳态 ~~0.25s，dequant/requant 是访存便宜的逐元素操作，不引入可感知开销）。
> 显存：serving **peak 26.24→25.79GB（−0.45）、reserved 31.42→29.38GB（−2.04，=27.36 GiB，+ctx≈27.9 GiB，
> 余量从 ~2.2 → ~4 GiB）**。注意 **reserved 降幅（−2GB）远大于 allocated（−0.45GB）**：自注意力 KV 的大块连续
> buffer（≤1980 token×40 head×128×40 层×2）对半后，allocator 的预留池 / 碎片同步收缩，reserved 收益更明显。
> action_only 是单 cache、窗口又被 `local_attn_size=9` 截断，绝对收益有限（~~0.8GB 量级）；**真正大头在 normal
> （CFG 双 cache、窗口更长）。**
>
> **+ KV cache fp8 实测（normal，关键收益）**：精度零损失（L1 0.011161→0.011211、MSE 0.000656→0.000659，噪声）。
> 显存 serving **peak 27.51→26.32GB（−1.19）、reserved 32.53→29.54GB（−2.99，=27.51 GiB，+ctx≈28.0 GiB，
> 余量从 ~1.2 → ~4 GiB）** —— normal 拿到了和 action_only 一样宽裕的余量，**正式从"贴上沿"彻底脱险**。
>
> **⏱️ 代价：normal 慢 ~7%（这是 KV fp8 的本质，不是 bug）**。attention kernel（TE/FlashAttn）只吃 bf16，
> 所以每层每步要把整段 KV 窗口 **读时 dequant、写时整窗 per-head requant**，这是 bf16 版没有的额外访存 passes，
> **纯为省字节、换不到 fp8-attention 算力**。normal 走 CFG = cond+uncond **两套 cache**，开销 ≈ action_only 的 2×，
> 叠在 0.65s 基线上显出来：Diffusion 0.46–0.54→**0.49–0.59s**、server Total 0.59–0.66→**0.63–0.73s**。
> action_only 单 cache、绝对量小，几乎看不出（<0.02s）。**结论：KV fp8 = 用 normal 的 ~7% 速度换 normal 的
> ~3GB 显存余量；需要余量就开，不缺显存可不开，action_only 开不开都近乎免费。**
>
> **⚙️ 工程验证（关键）**：本次最担心 fp8 KV 的「`(fp8数据, scale)` 元组」流经 `torch.compile + cudagraph` 会炸图。
> 实测 **warmup-both 12 个 call 全过、action_only 47 + normal 43 个 call 稳态服务零报错**，无 `cudagraph` / recompile
> 异常 →「scale 跟 cache 走（不进 module buffer）+ 元组承载、不改返回元数」的设计成立。代价是 fp8 KV 分支进编译图后
> **一次性编译时间变长**（warmup 总 ~7430s，normal warmup 的 `KV Cache Creation` 计时段把首编时间计了进去；
> 稳态该步仍 0.05–0.08s，不影响推理）。

### B6.1 耗时（两个口径：client 端 / server 端分步）

- **client 端**（含 websocket 往返）：每次 infer 的 `time`。
- **server 端**（`Time taken: ...` 日志）：单次 forward 的 Total + 分步（Text Encoder / Image
Encoder / VAE / KV Cache Creation / **Diffusion** / Scheduler）。Diffusion = DiT 8 步去噪，是大头。


| 配置                                                       | client/次     | server Total | Diffusion       | KV创建        | ImageEnc | TextEnc      | VAE      | Scheduler |
| -------------------------------------------------------- | ------------ | ------------ | --------------- | ----------- | -------- | ------------ | -------- | --------- |
| **bf16**（action_only, 稳态）                                | ~0.25–0.29 s | ~0.23–0.26 s | **0.16–0.19 s** | 0.02–0.03 s | 0–0.06 s | ~0.01 s      | 0–0.02 s | ~0 s      |
| **bf16**（normal, 稳态）                                     | ~0.71–0.78 s | ~0.69–0.75 s | **0.58–0.64 s** | 0.05–0.07 s | 0–0.06 s | ~0.02 s      | 0–0.02 s | ~0 s      |
| **fp8 dynamic**（action_only）                             | ~0.23–0.27 s | ~0.20–0.23 s | **0.14–0.17 s** | 0.02–0.03 s | 0–0.06 s | ~0.01 s      | 0–0.02 s | ~0 s      |
| **fp8 dynamic**（normal）                                  | ~0.60–0.67 s | ~0.57–0.64 s | **0.47–0.53 s** | 0.05–0.07 s | 0–0.06 s | ~0.02 s      | 0–0.02 s | ~0 s      |
| **fp8 + T5 fp8(weight only)**（action_only）               | ~0.23–0.25 s | ~0.21–0.24 s | **0.14–0.16 s** | 0.02–0.03 s | 0–0.06 s | ~0.02 s      | 0–0.02 s | ~0 s      |
| **fp8 + T5 fp8(weight only)**（normal）                    | ~0.62–0.69 s | ~0.60–0.66 s | **0.47–0.54 s** | 0.05–0.07 s | 0–0.06 s | ~0.04 s      | 0–0.02 s | ~0 s      |
| **fp8(dyn,TE)+T5fp8(weight only)+emb int8**（action_only） | ~0.22–0.25 s | ~0.21–0.24 s | **0.14–0.16 s** | 0.02–0.03 s | 0–0.06 s | ~0.02 s      | 0–0.02 s | ~0 s      |
| **fp8(dyn,TE)+T5fp8(weight only)+emb int8**（normal）      | ~0.60–0.68 s | ~0.59–0.66 s | **0.46–0.54 s** | 0.05–0.07 s | 0–0.06 s | ~0.03 s      | 0–0.02 s | ~0 s      |
| **+KV cache fp8（self-attn）**（action_only）                | ~0.23–0.27 s | ~0.22–0.27 s | **0.15–0.18 s** | 0.02–0.04 s | 0–0.06 s | ~0.02 s      | 0–0.02 s | ~0 s      |
| **+KV cache fp8（self-attn）**（normal）                     | ~0.64–0.75 s | ~0.63–0.73 s | **0.49–0.59 s** | 0.05–0.08 s | 0–0.06 s | ~0.03–0.05 s | 0–0.02 s | ~0 s      |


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
  → ⚠️ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 与 inductor cudagraph trees **不兼容**（torch 2.8
    warmup 必崩 `Expected curr_block->next == nullptr ...`），**不可用**。改用 `--max-gpu-gb 32` 卡上限：
    allocator 在 32GB 上限下会主动 `cudaFree` 空闲缓存段来腾地，等价于真 32GB 卡的行为。

> **进展（叠加 T5 fp8 后，warmup 仍用 both）**：DiT fp8 + T5 fp8 把两种 mode 的 **peak(allocated) 都压到 < 32GB**
> （action_only 27.29 / normal 28.56），reserved 也降到 **32.46 / 33.57GB（十进制）= 30.2 / 31.3 GiB**。

> **✅ 已坐实（两种 mode）**：`--max-gpu-gb 32`（真实模拟 32 GiB 卡 = pool 31.49 GiB + ctx 0.51 GiB）下，
> **warmup-both + action_only + normal serving 全程零 OOM**。所以两种 mode **都确认能进 32GB 5090**。关键认知是
> 上面的**单位坑**：reserved 是十进制 GB，换成 GiB（÷1.074）后 action_only 30.26 / normal 31.29 GiB 都 < 32 GiB 卡。
> **但 normal 仅余 ~0.2 GiB，非常贴边。**

> **✅ 再叠 token_embedding int8（两种 mode 实测）**：各打点整体下移 ~1GB，零精度损失（action_only L1
> 0.011239 / normal 0.011161）。serving reserved：action_only 32.49→**31.42GB=29.26 GiB**（余 ~2.2 GiB）、
> **normal 33.60→32.53GB=30.29 GiB**（余 ~1.2 GiB）。**关键：normal 余量从 ~0.2 → ~1.2 GiB，拉回安全区，
> 和 action_only 同级。** 这是给 normal 腾余量的最低成本一步（零损失、零提速代价）。

**剩余工作 / 给 normal 留更多安全余量**（按收益排序）：

1. **KV cache 走 fp8（self-attn，per-head scale）—— ✅ 已实现并两种 mode 实测**：用 `--fp8-kv-cache`（脚本 `FP8_KV=1`）开启。
  reserved：action_only −2.04GB（→29.38GB）、**normal −2.99GB（32.53→29.54GB，余量 1.2→~4 GiB，收益大头）**；精度零损失、编译图零报错。
  代价：**normal 慢 ~7%**（dequant/requant 额外访存，纯省显存不提速），action_only 几乎不受影响。仅自注意力，交叉注意力 cache 仍 bf16。
2. CLIP 图像塔等剩余 bf16 模块量化（增量小）。
3. 真机只用 action_only 时 `--warmup-mode action_only`，避免 normal 撑大预留池。

> 注：`set_per_process_memory_fraction` 只卡 PyTorch 缓存池；server 已**动态量 context 再从预算扣除**
> （`pool = 32GiB − ctx`），使「pool + ctx = 32 GiB」与真卡物理总量一致。需在**独占卡**上测（否则别人的
> 占用会被算进 ctx）。`expandable_segments` 与 cudagraph trees 不兼容，已弃用。

### B6.3 显存三个打点的完整演化（server 日志原始数据）

每个 server 进程（一种量化配置）只有 **1 组 加载/warmup** 打点；serving 打点按本次 client 跑的模式（action_only / normal）区分。`--warmup-mode both` 会把两种模式都编译一遍，所以 warmup 峰值含 normal 的大激活；之后 `reset_peak_memory_stats()`，serving 的 peak 只反映稳态。格式 `alloc / peak / reserved`（GB）。


| 打点                          | bf16                                | fp8 dynamic                          | **fp8 + T5 fp8(weight only)**                 | **+ emb int8（模拟32G）**     | **+ KV fp8（模拟32G）**            |
| --------------------------- | ----------------------------------- | ------------------------------------ | --------------------------------------------- | ------------------------- | ------------------------------ |
| ① 加载峰值（streaming 分块量化）      | —（bf16 直接整模 `.to(cuda)`，峰值≈整模 33GB） | DiT 常驻 **16.82**，**load peak 17.22** | DiT 16.82 + T5 → 常驻 **23.56**，load peak 23.56 | + emb int8 → 常驻 **22.51** | 同左（KV 不改权重）                    |
| ② after model load（权重落地）    | 45.94 / 45.94 / 46.09               | 29.73 / 29.73 / 30.51                | **25.14** / 25.14 / 26.03                     | **24.09** / 24.09 / 24.98 | **24.09** / 24.09 / 24.98      |
| ③ after warmup（both，真实总峰值）  | 45.95 / **51.78** / 51.56           | 29.74 / **35.58** / 36.07            | 25.15 / **30.99** / 31.09                     | 24.10 / **29.94** / 30.05 | 24.10 / **27.85** / 28.20      |
| ④ serving · action_only（稳态） | ~47.7 / **48.09** / 52.82           | ~31.5 / **31.88** / 37.36            | ~26.5 / **27.29** / 32.46                     | ~25.5 / **26.24** / 31.42 | ~25.0–25.6 / **25.79** / 29.38 |
| ④ serving · normal（稳态）      | ~48.6 / **49.35** / 53.91           | ~32.4 / **33.15** / 38.37            | ~27.8 / **28.56** / 33.57                     | ~26.0 / **27.51** / 32.53 | ~25.1–26.3 / **26.32** / 29.54 |


> 读法：① fp8 的 streaming 把加载峰值压到 17.22GB（bf16 走整模 `.to` 会瞬时占满整模 33GB，是 32G 卡的第一个 OOM 点）；② 权重落地 fp8 比 bf16 省 ~~16GB（29.73 vs 45.94，正是 DiT 33→16.8 的差）；③ warmup 峰值 > 落地值，是 both 把 normal 的大激活也编译进来撑高的；④ serving 阶段 normal 比 action_only 再高 ~~1.3GB（更大激活）。**真正决定能否进 32G 的是 ④ 的 reserved**（见 B6.2）。
> **+ T5 fp8 后**：两种 mode 的 **peak(allocated) 都已 < 32GB**（action_only 27.29 / normal 28.56），reserved 32.46 / 33.57（十进制 GB）= **30.2 / 31.3 GiB**。
> **模拟 32 GiB 卡（`--max-gpu-gb 32`）实测**：进程被卡到 `ctx 0.51 + pool 31.49 = 32 GiB`，**两种 mode 全程（warmup-both + serving）零 OOM** → 坐实能进 5090。打点（GiB 换算）：② after load 25.14GB=23.4 GiB；③ warmup-both 峰值 30.99GB=**28.86 GiB**（余 ~3 GiB）；④ serving reserved — action_only 32.49GB=**30.26 GiB**（+ctx≈30.8，余 ~1.2 GiB）/ normal 33.60GB=**31.29 GiB**（+ctx≈31.8，**仅余 ~0.2 GiB，贴上沿**）。
> **+ token_embedding int8 后（两种 mode 实测）**：整体再降 ~1GB（最右列）。零精度损失。④ serving reserved：
> action_only 31.42GB=**29.26 GiB**（+ctx≈29.8，余 ~2.2 GiB）、normal 32.53GB=**30.29 GiB**（+ctx≈30.8，余 ~1.2 GiB）。
> **normal 余量从 0.2 → ~1.2 GiB，拉回安全区。** 两种 mode 都在 32GiB cap 下零 OOM 且留 ~1.2GiB 余量（仍可上 KV cache fp8 再留余）。
> **+ KV fp8 后（最右列，两种 mode 实测）**：KV 不改权重，故 ①② 与上一列相同；③ warmup-both
> 峰值 **29.94→27.85GB（−2.1GB）**——warmup 编译 normal 时它的大 KV cache 已是 fp8，直接把 both 峰值拉低；
> ④ serving reserved：action_only **31.42→29.38GB=27.36 GiB（余 ~2.2→~~4 GiB）**、
> normal **32.53→29.54GB=27.51 GiB（余 ~~1.2→~~4 GiB）**。**normal 是收益大头（−2.99GB），从贴上沿彻底脱险，
> 余量拉到和 action_only 同级。** 代价是 normal 慢 ~7%（dequant/requant 额外访存，见上 B6 分析）。

---

## C. 部署用启动命令（量化版，照搬即用）

### C0. 真机 5090 部署前置准备（主机侧，实测踩坑）

> 在 80GB H100 上用 `--max-gpu-gb 32` 验证的是 **GPU 显存**能进 32GB；但搬到真 5090 工作站
> （实测 `dexmate-desktop`：**62GB RAM + 32GB GPU**）时，先卡在**主机侧**的三个坑，依次解决：

1. **主机内存（RAM）不足 → 加载期 OOM（与 GPU 显存无关）**。模型加载要先在 CPU 上建 fp32 骨架
   （16.48B×4B ≈ 66GB）+ 读 checkpoint（~43GB），峰值远超 62GB。已做两件事：
   - 代码侧：`base_vla.from_pretrained` 改为**逐 shard `assign` 流式加载**（见 §B2），峰值 109→~86GB；
   - 部署侧：**加 swap 兜底**这一次性峰值（加载完权重量化进 GPU 后，CPU 内存即回落，swap 闲置，
     **不影响推理速度**）。一次性命令（加 64GB swap → 总 ~95GB swap）：

```bash
sudo fallocate -l 64G /swapfile2 && sudo chmod 600 /swapfile2 && sudo mkswap /swapfile2 && sudo swapon /swapfile2
free -h   # Swap 应 ~95Gi。要开机自动挂载再加: echo '/swapfile2 none swap sw 0 0' | sudo tee -a /etc/fstab
```

2. **checkpoint 里的组件路径指向训练集群（beegfs）**。`config.json` + `experiment_cfg/conf.yaml` 里
   VAE / T5 / CLIP / tokenizer 的 `*_pretrained_path` 若是 `/mnt/beegfs/...`，本地不存在会触发去
   HuggingFace 下载（或失败）。改成本地路径（本仓库已把 base 权重放在 `checkpoints/`）：

```bash
CKPT=./checkpoints/dz_g1neck_pnp_pourwater_latentpretrain/checkpoint-12000
sed -i 's#/mnt/beegfs/shared/wam_models#'"$(pwd)"'/checkpoints#g' \
    "$CKPT/config.json" "$CKPT/experiment_cfg/conf.yaml"
# 校验：本地确有 checkpoints/Wan2.1-I2V-14B-480P/{Wan2.1_VAE.pth,models_t5_*,models_clip_*} 和 checkpoints/umt5-xxl/
```

3. **systemd-oomd 会基于内存压力提前 SIGKILL**（Ubuntu 桌面默认开）。加载换页时压力高，进程会**无
   traceback 地突然消失**。逐 shard assign 把峰值降到 ~86GB 后，实测**不再触发**；若你的机器 RAM 更小
   仍被杀，再临时关闭：`sudo systemctl disable --now systemd-oomd`（关掉后仍有内核 OOM 兜底，只是不再
   基于压力提前杀）。

4. **系统同时装了 CUDA 12 和 CUDA 13 → Transformer Engine 在 warmup 跑 fused attention 时报错**。
   错误：`RuntimeError: Multiple libcudart libraries found: libcudart.so.12 and libcudart.so.13`
   （堆栈在 `cudnn_attention.py` 的 `tex.fused_attn_fwd`，发生在 `warmup_compile` 第 1 次 forward）。
   - 根因：**TE 2.10 只支持 CUDA 12.x**（C++ 内硬断言 `12020 ≤ cudart_version < 13000`，符号全部链接
     `@libcudart.so.12`）。它启动时会主动 `dlopen("libcudart.so.13")` 探测系统里有没有别的版本；
     `LD_LIBRARY_PATH` 里没有就**回退到全局 `ld.so.cache`**，经 `/usr/local/cuda`(→cuda-13) 成功加载
     `.so.13`，于是认定"系统同时有 12 和 13"直接拒绝。**与 torch / TE / 量化代码都无关，纯环境冲突。**
     （注：env 里的 `tensorrt_cu13` 是干扰项，它不自带 libcudart，跟本错误无关。）
   - TE 没有可跳过该检查的环境变量；`ld.so.cache` 是全局的，`dlopen` 回退到它时**没有干净的进程级屏蔽
     手段**（`LD_LIBRARY_PATH` 优先级不够、塞假文件 glibc 会跳过继续找）。所以只能从 `ld.so.cache` 里
     摘掉 cuda-13 的 libcudart（cuda-13 本体保留，仍可用显式路径 `/usr/local/cuda-13` 调用）：

```bash
# 把引入 cuda-13 libcudart 的 3 个 ldconfig 注册移走（可逆，保留 .disabled 备份）
sudo mv /etc/ld.so.conf.d/000_cuda.conf     /etc/ld.so.conf.d/000_cuda.conf.disabled    # /usr/local/cuda→cuda-13，关键
sudo mv /etc/ld.so.conf.d/987_cuda-13.conf  /etc/ld.so.conf.d/987_cuda-13.conf.disabled
sudo mv /etc/ld.so.conf.d/gds-13-0.conf     /etc/ld.so.conf.d/gds-13-0.conf.disabled
sudo ldconfig
ldconfig -p | grep libcudart   # 预期只剩 .so.12（cuda-12 由 988_cuda-12.conf / gds-12-8.conf 提供，不受影响）
# 回滚：把 3 个 .disabled 改回原名再 sudo ldconfig
```

   - 复现/验证只需 ~2 秒（不必等十几分钟的整模 warmup）：

```bash
python - <<'PY'
import os, torch
from groot.vla.model.dreamzero.modules.cudnn_attention import DotProductAttention
dpa = DotProductAttention(num_attention_heads=40, kv_channels=128).cuda()
q = torch.randn(1, 220, 40, 128, dtype=torch.bfloat16, device="cuda")
print("FUSED_ATTN_OK", tuple(dpa(q, q, q).shape)); torch.cuda.synchronize()
PY
```

> 完成 1/2/4 后即可启动；3 视情况。下面是干净的启动命令。

### C1. 启动命令

这是给真机部署的「干净版」启动命令——和原来非量化的命令**格式完全一致**，只是把量化开关加上。
**不含** `--max-gpu-gb`（那个只用于在大卡上模拟 32GB 验证，实际部署不需要、也不应加）。

**原来（非量化，bf16）：**

```bash
PYTHONPATH=. python -m torch.distributed.run --standalone --nproc_per_node=1 \
    scripts/serve/g1_sonic_server.py \
    --port 5000 \
    --enable-dit-cache \
    --include-neck \
    --model-path ./checkpoints/dreamzero_g1_sonic_throw_trash_wan/checkpoint-8500 \
    --warmup-mode both
```

**现在（全量化，可直接塞进 5090/32GB）：**

```bash
# 持久化 torch.compile/Inductor 编译缓存：放到 $HOME 下（默认是 /tmp/torchinductor_<user>，重启机器/清 /tmp 会丢）。
# 下次启动相同图可命中缓存、跳过绝大部分 Triton/C++ 编译，显著缩短 warmup（只省"编译"，不省模型加载+量化）。
export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/dreamzero/inductor

PYTHONPATH=. python -m torch.distributed.run --standalone --nproc_per_node=1 \
    scripts/serve/g1_sonic_server.py \
    --port 5000 \
    --enable-dit-cache \
    --include-neck \
    --model-path ./checkpoints/dreamzero_g1_sonic_throw_trash_wan/checkpoint-8500 \
    --warmup-mode both \
    --fp8 \
    --fp8-mode dynamic \
    --fp8-text-encoder \
    --fp8-token-embedding \
    --fp8-kv-cache
```

新增的 5 个量化开关，各自独立、可单独取舍：


| 开关                      | 作用                                                           | 备注                             |
| ----------------------- | ------------------------------------------------------------ | ------------------------------ |
| `--fp8`                 | DiT 权重 fp8（streaming 分块量化，加载不 OOM）                           | **必开**，省最多（DiT 33→16.8GB）      |
| `--fp8-mode dynamic`    | fp8 模式：`dynamic`（W8A8 真 fp8 GEMM，normal 还略提速）/ `weight_only` | 配合 `--fp8`，默认 `dynamic`        |
| `--fp8-text-encoder`    | T5 文本编码器 fp8（weight-only，省 ~5.5GB）                           | 让 normal 也进 32GB 的关键           |
| `--fp8-token-embedding` | T5 词嵌入表 int8（省 ~1GB）                                         | 给 normal 再留余量                  |
| `--fp8-kv-cache`        | 自注意力 KV cache 存 fp8（per-head，省 reserved ~2–3GB）              | 纯省显存，**代价 normal 慢 ~7%**；嫌慢可不加 |


另外两个**非量化**开关（部署时一般都不用加，列在此以免混淆）：


| 开关               | 作用                                                                  | 备注                                                                                        |
| ---------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `--max-gpu-gb N` | 把本进程 GPU 显存硬卡到 N GiB（`set_per_process_memory_fraction` + 扣 context） | **仅用于在大卡上模拟小卡验证**（如在 80GB H100 上 `--max-gpu-gb 32` 验能否进 5090）。默认 `None` 完全不生效，**真机部署不要加** |
| `--save-dumps`   | 每个 chunk 多存一份调试产物（输入帧 / VAE 解码的预测视频 / state-action npy / 对比视频）      | **会明显拖慢推理**（每 chunk 多一次 VAE decode + 大量写文件）；默认关，**部署不要加**，仅调试时用                           |


说明：

- **精度**：上述全开后，action_only / normal 的 L1 相对 bf16 基线变化 <0.3%（噪声级），实测见 B6 表。
- **速度**：`--fp8 --fp8-mode dynamic` 在 normal 上略提速；`--fp8-kv-cache` 会让 normal 慢 ~7%（attention 前要把 fp8 KV dequant 回 bf16），action_only 几乎不受影响。**如果只跑 action_only 部署、且不缺那 2–3GB，可以不加 `--fp8-kv-cache`。**
- **不加 `--max-gpu-gb`**：这个 flag 默认 `None`、完全不生效，只是之前在 80GB H100 上「模拟 32GB 卡」验证用的。真机部署不要加。
- **显存日志**：server 每次 infer 会打一行 `[mem]...alloc/peak/reserved`（只读 allocator 账本，微秒级、不拖慢推理），方便观察真实占用，无需关闭。
- **warmup 加速（`TORCHINDUCTOR_CACHE_DIR`）**：设到 `$HOME` 下的持久目录可让 Inductor 编译产物跨重启复用，第二次起 warmup 的编译阶段大幅缩短。**命中需要 torch/triton 版本、GPU 型号、源代码、输入 shape、Inductor 配置全部不变**，任一变化会 miss 重编；且只省"编译"，模型加载+FP8 量化、CUDA graph 捕获每次仍要重做。首次启动（冷缓存）不会变快。

---

## D. 总结（全部改动一览）

> 一句话：**把 DreamZero 的推理显存从 ~53GB 压到 ~29.5GB（reserved，≈27.5 GiB），fast / slow 两种 mode 都能塞进一张 32GB 的 RTX 5090；精度近乎无损，部署延迟大幅下降。** 这让没有 80GB 数据中心卡（A100/H100-80G）的 lab，用消费级/工作站级的 5090 就能跑全流程推理——开源后门槛从"数据中心卡"降到"32GB 单卡"。

### D1. 显存（核心成果）


| 口径                               | bf16（之前） | 全量化（现在）      | 物理 GiB   |
| -------------------------------- | -------- | ------------ | -------- |
| fast mode (action_only) reserved | 52.82 GB | **29.38 GB** | 27.4 GiB |
| slow mode (normal) reserved      | 53.91 GB | **29.54 GB** | 27.5 GiB |
| peak(allocated)                  | 48–49 GB | 25.8–26.3 GB | —        |


- 两种 mode 都压到 **32GiB 卡留 ~4 GiB 余量**。**关键佐证**：H100 上用 `--max-gpu-gb 32` 真实模拟 32GiB 卡（pool+context 硬卡到 32GiB），warmup（两 mode 都编译）+ 连续服务全程**零 OOM** → 坐实能进 5090，非估算。
- **加载期的隐性 OOM 也解决了**：DiT 走 **streaming 分块量化**（逐 block 上 GPU 量化），bf16 全 DiT（~33GB）从不一次性落 GPU，加载峰值仅 **17.2GB**；DiT 权重本身 33→16.8GB。

### D2. 速度

fast mode 在 H100 上 **~240ms / 24 个 action**；之前 A100 ~2s/chunk。这 ~8× 提升是**四因素叠加**：

1. **显卡**：A100 → H100/5090（算力/带宽/launch 更优，5090 延迟更低）；
2. **fast vs slow mode**：action_only 跳过 video token 去噪，本身比 normal 快 ~3.5×（0.24s vs 0.65s，大头）；
3. **跳过 uncond CFG**：action_only 不跑无条件分支，省一半 forward；
4. **量化**：fp8 dynamic 真 fp8 GEMM——但加速**只在 normal（M 大、compute-bound）明显**（~−17%）；action_only 是 memory/launch-bound（M≈25），量化几乎不提速，它的快来自 1/2/3。

> 严谨补充：量化对 **fast mode 主要是"省显存"而非"提速"**；`--fp8-kv-cache` 甚至让 **slow mode 慢 ~7%**（attention 前要把 fp8 KV dequant 回 bf16），故 KV 量化设为**可选**。

### D3. 精度

open-loop（扔垃圾 episode）逐步验证，**全量化 vs bf16 基线 L1 变化 <0.3%（噪声级）**：fast mode L1 0.01111→0.01128、slow mode 0.01103→0.01121，MSE 基本不变 → **视为无损**。

### D4. 优化清单（按添加顺序 / 各自买到什么）


| 步骤              | 手段                                           | 主要收益                          |
| --------------- | -------------------------------------------- | ----------------------------- |
| ① attention 后端  | 换 **TE**（Transformer Engine，自注意力 + 交叉注意力）    | 对齐 benchmark、配合 fp8           |
| ② DiT 权重        | **fp8 dynamic**（W8A8，torchao，streaming 分块量化） | DiT 33→16.8GB；normal 略提速      |
| ③ T5 文本编码器      | **fp8 weight-only**                          | ~5.5GB；让 normal 也进 32GB       |
| ④ T5 词嵌入表       | **int8 per-row weight-only**                 | ~1GB；给 normal 再留余量            |
| ⑤ 自注意力 KV cache | **fp8 per-head scale**（可选）                   | reserved ~2–3GB；代价 normal −7% |


——全部**一步步加、每步用 server+client 验证显存/精度/耗时**，主线目标是压显存（注意力/KV 原本都是 bf16）。

### D5. 工程亮点

- **量化与 mode 无关**：normal 与 action_only 共用同一套量化权重，一次量化两条路都生效，可随时切换。
- **KV cache fp8 的难点**在于它处在 `torch.compile + cudagraph` 热路径里：做法是 **scale 跟着每条 cache 走（打包成 `(fp8数据, scale)` 元组、不进 module buffer、不改返回元数）**，从而 cond/uncond 的 CFG 双 cache 不串、且不破坏 cudagraph 捕获——实测 warmup + 连续服务零报错。
- **开关独立可取舍**（`--fp8 / --fp8-text-encoder / --fp8-token-embedding / --fp8-kv-cache`）；`--max-gpu-gb` 仅作验证、默认完全不生效，部署零负担。

