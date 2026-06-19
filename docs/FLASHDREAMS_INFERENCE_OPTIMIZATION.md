# FlashDreams 推理优化迁移记录（DreamZero）

> **⚠️ 历史记录说明（2026-06）**：本文第 3 节描述的 **FlashDreams 融合 Triton RoPE kernel 迁移已实测确认无收益**
> （compute-bound 的 16.48B 模型 GEMM 主导，RoPE 占比太小，实测 ~3%，基本可忽略），相关代码已全部从仓库移除：
> 删除了 `flashdreams_rope_kernel.py`，回退了 `wan_video_dit_action_casual_chunk.py` 里的 opt-in 分发与
> `causal_rope_action_apply_triton` / `_assemble_action_state_freqs`，并清掉了 benchmark 脚本里的 `--triton-rope` 开关。
> 本文保留 RoPE 相关内容仅作迁移与分析的历史记录，**不代表当前代码状态**；其余对代码库结构 / attention 后端 /
> 量化等的分析与结论仍然有效。

本文记录：
1. 对 `external/flashdreams`（NVIDIA FlashDreams）推理优化技术的完整理解；
2. 与 DreamZero 现有推理代码的差距分析（哪些已有、哪些可借鉴）；
3. 本次实际迁移的内容（**FlashDreams 融合 Triton RoPE kernel**）及使用方法；
4. 一个**不依赖 checkpoint / 不下载权重**的推理速度测试脚本；
5. 后续可继续迁移的优化（预分配滚动 KV cache、CUDA Graph）的落地方案。

> 相关分析对话见 [flashdreams优化分析](90f7fc49-e1ce-4c5d-b73d-0457f4d4fb39) 与
> [DreamZero推理路径分析](34dca50d-b6f5-4d03-b50c-103032a87247)。

---

## 1. FlashDreams 做了什么优化

FlashDreams 是 NVIDIA 面向「交互式自回归视频/世界模型」的高性能推理库。其推理管线分三层：

```
StreamInferencePipeline (encode → diffuse → decode)
  └── DiffusionModel (scheduler 去噪循环 + transformer.predict_flow)
        └── Wan21Transformer (RoPE + KV cache + CUDA Graph + torch.compile)
              └── WanDiTNetwork (N 层 Block)
```

核心优化机制（按可迁移价值排序）：

| # | 优化 | FlashDreams 文件 | 原理 |
|---|------|------------------|------|
| 1 | **融合 Triton RoPE kernel** | `core/attention/rope_kernel.py` | 推理专用、原地、无 autograd 的 3D RoPE。等价替换 TransformerEngine 的 `apply_rotary_pos_emb`，把 cos/sin 计算融进一个 kernel，避免 Python 端 `view_as_complex`/多次 elementwise。 |
| 2 | **Block KV Cache（预分配+滚动窗口）** | `core/attention/kvcache.py` | 固定大小 buffer：`[sink tokens | local window]`。稳态时窗口左滚 `chunk_size`，写最右 chunk。buffer 地址稳定 → CUDA Graph 友好、零额外分配。 |
| 3 | **CUDA Graph** | `infra/cuda_graph.py` | warmup→capture→replay；filling 阶段 eager，steady 阶段 replay。cond/uncond 各一图。 |
| 4 | **torch.compile** | `infra/compile.py` | 默认 `max-autotune-no-cudagraphs`，与外层 CUDAGraphWrapper 协作。 |
| 5 | **SDPA 后端选择** | `core/attention/native.py`, `cp.py` | cudnn / flash / efficient / math，Wan 默认 cuDNN；多卡 ring/ulysses context parallel。 |
| 6 | **KV 更新时机分离** | `infra/diffusion/model/base.py` | 去噪循环内**不更新** self-attn KV；clean latent 在 `finalize()` 用 `context_noise=0` 再跑一次 forward 才写入。`finalize` 可后台线程隐藏延迟。 |
| 7 | **Few-step Flow-Matching 调度器** | `infra/diffusion/scheduler/fm*.py` | 蒸馏 4 步 + renoise。 |
| 8 | **KV-cache-relative RoPE** | `core/attention/rope.py` | 有界 cache 下，K 存未旋转，读 cache 时按 slot 位置旋转，配合长 rollout 小窗口。 |
| 9 | **FP8 + native CUDA 扩展** | OmniDreams native（Blackwell/GB300） | H100/Hopper 不走此路径。 |

---

## 2. 与 DreamZero 现有推理代码的差距分析

DreamZero 的核心 DiT 是
`groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py` 的
`CausalWanModel`（基于 Wan2.1-I2V-14B，40 层，CausVid 风格因果分块），推理入口在
`groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py`
的 `WANPolicyHead.lazy_joint_video_action`。

对照 FlashDreams：

| 优化 | DreamZero 现状 | 结论 |
|------|----------------|------|
| KV Cache | ✅ 已有（`CausalWanSelfAttention.forward`），但用 `torch.cat([cache, k])[-max:]` 每步增长+切片 | **可优化**：每步每层产生新分配，且对 CUDA Graph 不友好（见 §5） |
| Causal/blockwise attention | ✅ `_blockwise_causal_flash_attn` + 手工 block 切片 | 已有 |
| Attention 后端 | ✅ FA2/FA3/TE/torch（`wan2_1_attention.py`，env `ATTENTION_BACKEND`） | 已有，比 FlashDreams 更全 |
| torch.compile | ✅ `post_initialize()` 编译 blocks（`reduce-overhead`） | 已有 |
| Few-step + 跳步 | ✅ `num_inference_timesteps` + `dit_step_mask` + `DYNAMIC_CACHE_SCHEDULE` | 已有 |
| **RoPE** | ⚠️ **默认走 float64 polar 路径**（`causal_rope_action_apply_polar`：`torch.view_as_complex(x.to(torch.float64))`），**每层每步**都算 | **本次迁移点**：float64 复数乘在 GPU 上很慢 |
| CUDA Graph | ❌ 无 | 后续可做（§5），前置条件是预分配 KV cache |
| 预分配滚动 KV cache | ❌ 无 | 后续可做（§5） |

**结论**：DreamZero 已相当成熟，最直接、最安全、收益明确的迁移点是
**用 FlashDreams 的融合 Triton RoPE kernel 替换默认的 float64 polar RoPE**。

---

## 3. 本次迁移内容：FlashDreams 融合 Triton RoPE kernel

### 3.1 改动文件

| 文件 | 改动 |
|------|------|
| `groot/vla/model/dreamzero/modules/flashdreams_rope_kernel.py` | **新增**。从 `external/flashdreams/.../core/attention/rope_kernel.py` 原样 vendoring（仅加来源说明头），导出 `apply_rotary_pos_emb`。 |
| `groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py` | **新增** `causal_rope_action_apply_triton` 与 `_assemble_action_state_freqs`；`causal_rope_action_apply` 增加 opt-in 分发；新增 env 开关 `DREAMZERO_TRITON_ROPE` 与懒加载 `_get_flashdreams_rope_fn`。 |
| `scripts/benchmark/benchmark_inference_speed.py` | **新增**。推理速度基准 + RoPE 正确性自检。 |

### 3.2 工作原理与正确性

FlashDreams kernel 对 **interleaved** 对 `(2k, 2k+1)` 做旋转：

```
out_a = a*cos(θ) - b*sin(θ)
out_b = b*cos(θ) + a*sin(θ)
```

这恰好等价于把复数 `(x[2k] + i·x[2k+1])` 乘以 `e^{iθ}` —— 也正是 DreamZero polar 路径
（`torch.view_as_complex` + 复数乘）所做的运算。因此两者**数值等价**。

DreamZero 的频率表由 `rope_params_polar` 生成，存的是 `e^{iθ}`（复数）。迁移时：

1. 复用 polar 路径完全相同的频率拼接逻辑（video freqs + 本 chunk 的 action/state freqs），见 `_assemble_action_state_freqs`；
2. 用 `torch.angle(e^{iθ}) = θ` 还原角度（θ 超过 π 时被 wrap，但 cos/sin 不变，结果不受影响）；
3. 构造 kernel 需要的全宽 interleaved 频率布局 `[θ0,θ0,θ1,θ1,...]`，shape `[S,1,1,D]`；
4. 调用 `apply_rotary_pos_emb(x, freqs_full, interleaved=True)`。

**已验证**：在 CPU 上用纯 torch 复现 kernel 的 interleaved 公式，与 polar 参考对比，
`max_abs_diff ≈ 6e-7`，`allclose=True`。基准脚本在 GPU 上还会用真实的
Triton kernel 输出再次对比 polar 参考（`atol/rtol=2e-2`，bf16 容差），**不通过则直接报错退出**，
避免静默产生错误结果。

### 3.3 如何启用

默认**关闭**，行为与之前完全一致。通过环境变量开启：

```bash
export DREAMZERO_TRITON_ROPE=True
```

约束/回退：
- 仅在 `x.is_cuda` 且 **未** 启用 `ENABLE_TENSORRT` 时生效，否则自动回退到原 polar/no-polar 路径；
- 仅作用于**推理**路径（`causal_rope_action_apply`，即 KV-cache 自回归去噪）。训练路径用的是另一个函数 `rope_action_apply`，未改动；
- 需要 `triton`（环境已自带 triton 3.4）。

### 3.4 为什么收益明确

- 原默认路径 `causal_rope_action_apply_polar` 用 **float64** 复数乘（`x.to(torch.float64)`），在 GPU 上远慢于 bf16，且每个 block（40 层）× 每个去噪步都执行；
- Triton kernel 用 bf16 原地计算、cos/sin 在单 kernel 内融合，访存更省；
- 这是 FlashDreams 在 Wan DiT 上的标准做法（替换 TE 的 fused rope）。

---

## 4. 推理速度测试脚本

`scripts/benchmark/benchmark_inference_speed.py`：**不 load checkpoint、不下载权重**，
随机初始化 `CausalWanModel`，构造假的「图像 latent + state + action」逐步喂入，模拟自回归
rollout，测 DiT 每步/每帧/整段延迟。

> 说明：脚本只测**核心 DiT**（视频+动作去噪），不含 text/image/VAE 编码器——这些是一次性、
> 跨去噪步缓存的，不在每步热路径上；DiT 才是延迟主体，也是优化作用点。

> **eager vs compiled**：脚本默认直接 new `CausalWanModel` 调 `_forward_inference`，是
> **eager（未 torch.compile）** 路径，不等于线上 `WANPolicyHead.post_initialize()` 编译后的速度。
> warmup（`--warmup`，默认 2 次 rollout）**不计入计时**，仅用于稳定显存/缓存；加 `--compile`
> 后 warmup 还会触发 `torch.compile`（编译也不计时）。比较优化收益建议固定 `--compile` 状态、
> 只切换被测开关（如 `--triton-rope`）。

> **Triton 缓存目录**：Triton 默认把 kernel 编译缓存写到 `$HOME/.triton`；若节点上 `$HOME`
> 只读会报 `PermissionError: .../home/...`。脚本已自动把 `TRITON_CACHE_DIR` /
> `TORCHINDUCTOR_CACHE_DIR` 指到 `/tmp/dreamzero_cache_<user>`；可用 `DREAMZERO_CACHE_DIR`
> 或直接 `export TRITON_CACHE_DIR=<可写目录>` 覆盖。线上推理服务若启用 Triton RoPE，也要确保
> 该缓存目录可写。

### 4.1 运行（在训练用的容器/conda 环境内，需 GPU）

```bash
cd /mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private

# 基线（默认 float64 polar RoPE + FlashAttention-2）
python scripts/benchmark/benchmark_inference_speed.py

# 启用 FlashDreams Triton RoPE
python scripts/benchmark/benchmark_inference_speed.py --triton-rope

# 更贴近线上：开 torch.compile（编译在 warmup 完成，不计时）
python scripts/benchmark/benchmark_inference_speed.py --compile
python scripts/benchmark/benchmark_inference_speed.py --compile --triton-rope

# 快速冒烟（小模型）
python scripts/benchmark/benchmark_inference_speed.py --num-layers 4 --num-ar-steps 3
```

常用参数：`--num-layers`（默认 40）、`--height/--width`、
`--num-inference-steps`（默认 **8** = `NUM_DIT_STEPS`）、`--num-ar-steps`、
`--num-cfg-passes {1,2}`（默认 **2** = 单卡 CFG 顺序跑 cond+uncond；2 卡拆分则设 1）、
`--mode {normal,action_only,both}`（默认 **both**）、
`--attention-backend {FA2,FA3,TE,torch}`（默认 **TE**，与线上一致）、`--triton-rope`、
`--compile [--compile-mode reduce-overhead]`、`--dtype`。

> 要逼近线上速度，**务必加 `--compile`**：默认 eager；线上 `g1_sonic_server.py` 会在 warmup
> 阶段对 DiT 做 `torch.compile`。

**两种推理模式**（对应 `g1_sonic_client.py --action-only` 开关）：

- **normal**：完整 video+action 去噪，跑整个 DiT（带 CFG）。
- **action_only**：跳过 video 生成，只让 action/state token 去噪并 attend 已缓存的 clean 帧
  （走 `_forward_action_only_blocks`，query 仅 action+state，且 `skip_cfg` → 单次 forward），
  因此显著更快。两种模式每个 block 开头的 conditioning commit 相同（线上仍会把观测帧写入 cache）。

`--mode both`（默认）会分别 warmup + 计时并各自打印 per-call / per-block / rollout 结果，便于直接对比两种模式的 DiT 速度。

### 4.2 输出

- 每次 DiT 去噪调用延迟（mean/median/min）；
- 每个自回归步延迟（= num_inference_steps × 单次）→ 对应控制频率（AR-steps/s）；
- 整段 rollout 延迟；
- 峰值显存。

对比 `--triton-rope` 开/关两次运行即可量化 RoPE 优化收益。

### 4.3 默认 shape（与**实际部署 checkpoint** 对齐）

默认值取自真实 checkpoint 的 `config.json` → `diffusion_model_cfg`
（如 `checkpoints/dreamzero_hand_pretrain_fsdp2/checkpoint-50000/config.json`）：

```
dim=5120, ffn=13824, heads=40, layers=40, in_dim=36(=16 latent+20 i2v cond), out_dim=16
num_frame_per_block=2, num_action_per_block=24, num_state_per_block=1
max_chunk_size=4, action_dim=48, max_state_dim=1
分辨率 320×176 像素 → latent 40×22 → patch(1,2,2) 后每帧 frame_seqlen=220 tokens
```

> 注意：config.json 里的 `num_inference_timesteps`（常为 4）在**推理时并不生效**——
> action head 硬编码 16 步 scheduler，并只在 `NUM_DIT_STEPS`(默认 8) 步真正调用 DiT。
> 所以 benchmark 的 `--num-inference-steps` 默认取 **8**，不从 config.json 读这个字段。
> g1_sonic 的真实结构请用其自己的 checkpoint config（`max_state_dim=43`、`action_dim=78`、
> `max_chunk_size=5` 等与 hand_pretrain 不同）。

> 这些与训练/部署 bash 脚本（`scripts/train/*.sh`、`scripts/test/benchmark_rlinf_patches.sh`）一致：
> `image_resolution_width=320 / height=176`、`num_frame_per_block=2`、`num_action_per_block=24`、
> `max_chunk_size=4`、`num_frames=33`。

**做到「一模一样」**：直接用 `--config-json <checkpoint>/config.json` 读取真实 DiT 配置，
脚本会据此构建随机权重模型（不下载、不 load 权重），保证结构/shape 与部署模型完全一致。

自回归循环已正确处理 `num_frame_per_block=2`：先用**独立首帧**（F=1）做一次 conditioning 入 cache，
之后每个 AR block 去噪 `num_frame_per_block` 帧 + 一个 action block（`num_action_per_block` 个 action
+ `num_state_per_block` 个 state），KV cache 按 `local_attn_size*frame_seqlen = (max_chunk_size*nfpb+1)*220`
封顶滚动。为满足模型内部断言（`action_register_length == num_action_per_block + num_state_per_block`），
每个 block 的 `action_horizon = num_action_per_block`。

### 4.4 与 `g1_sonic_server.py` 真实推理的逐项对齐

为让「DiT 速度测试 ≈ 实际推理」，benchmark 已对齐 server 的关键决定速度的因素：

| 维度 | 线上 `g1_sonic_server.py` | benchmark 现状 |
| --- | --- | --- |
| 注意力后端 | `ATTENTION_BACKEND=TE`（cuDNN/TE） | 默认 `--attention-backend TE` ✅ |
| torch.compile | `_forward_blocks` 用 `reduce-overhead, fullgraph=True, dynamic=False` | `--compile` 时**完全一致** ✅ |
| recompile_limit | 800 | `--compile` 时设 800 ✅ |
| 每 block DiT 次数 | scheduler 16 步，但仅 `NUM_DIT_STEPS`(默认 8) 步真正跑 DiT | `--num-inference-steps 8` ✅ |
| CFG（normal） | `cfg_scale=5.0`：单卡顺序跑 cond+uncond（2 次）；2 卡 `ip_size=2` 拆两卡（每卡 1 次） | `--num-cfg-passes`（默认 2=单卡；2 卡设 1）✅ |
| CFG（action_only） | `skip_cfg=True` → 只 cond，1 次 forward | action_only 模式恒为 1 次 ✅ |
| 模型结构/shape | 来自 checkpoint `config.json` | `--config-json <ckpt>/config.json` ✅ |
| warmup | `warmup_compile` 遍历各 KV 长度触发编译 | warmup rollout 同样遍历各 cache 长度 ✅ |
| 权重 | 真实 ckpt | 随机初始化（**不影响速度**）✅ |

**精确复现命令**（用你的 g1_sonic checkpoint 的 config）：

```bash
python scripts/benchmark/benchmark_inference_speed.py \
    --config-json <你的 g1_sonic checkpoint>/config.json \
    --compile --attention-backend TE \
    --num-inference-steps 8 --num-cfg-passes 1
```

> **仍存在、且本质无法在「单 GPU、不 load 权重」的脚本里复现的差异**（这些不影响单次 DiT
> 计算延迟，只影响端到端 wall-clock）：
> 1. **编码器/VAE**：线上每个 chunk 还有 text/image encoder + VAE tiled encode/decode（也都被 compile），
>    本脚本只测 DiT 去噪主干。
> 2. **2 卡 CFG 的 P2P 通信**：`_exchange_predictions` 的 isend/irecv 开销不计。
> 3. **`DYNAMIC_CACHE_SCHEDULE`**：若线上开启会按预测动态决定是否跳步，跳步数会变。
> 4. server 默认未设 `NUM_DIT_STEPS`，走代码默认 8；若你在启动脚本里设了别的值，请用相同 `--num-inference-steps`。
>
> 结论：加上 `--compile`、`--attention-backend TE`、正确的 `--config-json` 后，
> **单次 DiT 调用延迟 ≈ 线上每卡单次 DiT 延迟**；每个 AR block ≈ 单次 × `NUM_DIT_STEPS`(8)。
> 端到端控制频率还要叠加编码器/VAE 与通信开销。

---

## 4.5 端到端「全流程」分阶段计时脚本

`scripts/benchmark/benchmark_inference_speed.py` 只测 DiT 去噪主干（编码器/VAE 不在每步热路径，
被缓存）。为回答「**实际一次推理 step，各阶段各花多少时间**」，新增：

`scripts/benchmark/benchmark_full_pipeline.py`：**构造真实 `WANPolicyHead`（随机权重、不 load
checkpoint）**，跑**真实 `post_initialize`（torch.compile DiT+编码器+VAE）+ 真实
`warmup_compile`**，然后对**与 server 完全相同的 `lazy_joint_video_action` 编排**做分阶段计时。

### 为什么可信
- **编排一模一样**：直接调用线上同一个 `lazy_joint_video_action`（不是自己拼流程）。
- **编译/warmup 一模一样**：复用 `post_initialize` 与 `warmup_compile('both')`，编译延迟不计入。
- **随机权重不影响计时**：各阶段耗时只取决于结构/shape，不取决于权重数值，因此无需 load 任何 ckpt。
- **配置来自 `config.json`**：只读 config，不读权重（T5/CLIP/VAE/DiT 的加载被 monkeypatch 成 no-op）。

### 分阶段口径（与 `lazy_joint_video_action` 内置 CUDA Event 边界一致）
| 阶段 | 含义 | 何时跑 |
| --- | --- | --- |
| `text/T5 encode` | UMT5 文本编码器 forward（normal 含 cond+uncond 两路） | 每步 |
| `image encode` | CLIP + 首帧 VAE 条件 | 仅序列首帧（`current_start_frame==0`），稳态≈0 |
| `VAE encode` | 观测帧 → latent | 稳态每步 |
| `KV-cache fill` | 把干净 latent commit 进 KV cache 的 conditioning forward（`update_kv_cache=True`） | 每步 |
| `DiT denoise` | `NUM_DIT_STEPS`(默认 8) 次去噪 forward（`update_kv_cache=False`） | 每步 |
| `other` | 噪声生成 + scheduler.step + Python 开销（= wall − 以上各项） | 每步 |

> 计时用 CUDA Event 包裹 `encode_prompt / encode_image / vae.encode / _run_diffusion_steps`；
> 其中 `_run_diffusion_steps` 按 `kv_cache_metadata.update_kv_cache` 区分 **KV-fill vs denoise**。
> 首帧的 VAE 条件计入 `image encode`、不重复计入 `VAE encode`（用 reentrancy flag 去重）。

### 运行（需 GPU，在训练用 conda/容器内）
```bash
# 默认：自动发现一个 checkpoints 下的 config.json（其 DiT 子配置与 g1_sonic 一致），both 模式
python scripts/benchmark/benchmark_full_pipeline.py

# 精确对齐你的 g1_sonic 部署（推荐传真实 config.json）
python scripts/benchmark/benchmark_full_pipeline.py \
    --config-json <你的 g1_sonic checkpoint>/config.json \
    --modes both --steps 8 --num-dit-steps 8 --attention-backend TE
```
输出：normal 与 action_only 各自的「每步 wall（steps/s）」+ 上述每阶段 ms 与占比、峰值显存。

> 注意：会构造 ~28.6B 参数（DiT16.5B + T5 + CLIP + VAE）并直接以 bf16 上卡（**绝不先 fp32 上卡**，
> 否则瞬时显存翻倍 OOM）；峰值显存约 60GB+，需单张 H100/80G。

---

## 5. 后续优化优先级（按全流程实测占比排序）

`benchmark_full_pipeline.py`（H100，TE bf16，`--compile`，NUM_DIT_STEPS=8）实测每步耗时分布：

| 阶段 | normal | action_only |
|------|--------|-------------|
| **DiT denoise（8 forwards）** | **577.0 ms（84.0%）** | **175.4 ms（72.1%）** |
| KV-cache fill（conditioning） | 60.4 ms（8.8%） | 29.5 ms（12.1%） |
| text/T5 encode | 19.2 ms（2.8%） | 9.6 ms（4.0%） |
| image encode（CLIP+首帧VAE） | 14.1 ms（2.0%） | 14.1 ms（5.8%） |
| VAE encode（obs→latent） | 11.6 ms（1.7%） | 11.5 ms（4.7%） |
| other（noise/scheduler） | 4.4 ms（0.6%） | 3.2 ms（1.3%） |
| **每步 wall** | **686.8 ms（1.5 it/s）** | **243.3 ms（4.1 it/s）** |

> 关键事实：**DiT 去噪是绝对大头（70~84%）**，且模型是 **compute-bound（GEMM 主导）**。
> 因此「减少 DiT 算量」的优化收益最大，「减少 launch/分配开销」的优化收益很小。

### 5.A 第一梯队：直接砍 DiT 算量（收益最大）

**A1. Few-step 蒸馏：8 步 → 4 步（最高 ROI，训练侧）**
- DiT 去噪 ~2×（normal 577→~290ms，action_only 175→~90ms）。
- FlashDreams 用的是**已蒸好的 4 步模型**，它本身不做蒸馏。DreamZero 已是 CausVid 风格蒸馏产物，
  再降步数需**重训一个 student**（DMD / self-forcing / CausVid）。见 §8。

**A2. CFG 优化（仅 normal，~2×）**
- normal 每个 denoise-call 跑 cond+uncond 两路（`cfg_scale=5.0`）。
  - **双卡拆 CFG**（`ip_size=2`）：cond/uncond 各一卡 → normal DiT 减半（代码已支持）。
  - **Guidance 蒸馏**：把 CFG 蒸进单次 forward，单卡也 ~2×。
- action_only 已 `skip_cfg`，不受影响。

### 5.B 第二梯队：FlashDreams 结构性优化（结构正确，但对 compute-bound 收益小）

**B1. 预分配「滚动 + sink」KV cache**（`CausalWanSelfAttention.forward` 现用
`torch.cat([cache,k])[-max:]` 每步每层新分配+切片）。换成 FlashDreams 的定长 buffer
（`core/attention/kvcache.py::BlockKVCache`，`before/update/after` 四步原地写）。
**直接加速很小**；真正价值是 buffer 地址稳定 → 解锁 B2。
迁移要点：`_create_kv_caches` 预分配 `[2,B,sink+window,40,128]`，cat+slice 改原地写+维护 `_n_cached`。

**B2. CUDA Graph（依赖 B1）**：参考 `infra/cuda_graph.py::CUDAGraphWrapper`。但已实测
`reduce-overhead`（自带 cudagraph）收益很小（compute-bound，省 launch 无几）→ **低 ROI**。
若上独立 CUDA Graph，需把 `post_initialize` 的 compile 改 `max-autotune-no-cudagraphs` 避免双重 cudagraph。

### 5.C 第三梯队：小头（锦上添花）

- **KV-fill / conditioning pass overlap**（占 8~12%）：每步一次完整 video forward 提交 cache，
  可学 FlashDreams 把 finalize 放后台线程隐藏延迟（DreamZero 已用 `update_kv_cache=False` 部分对齐）。
- **编码器 / VAE**（各 2~6%）：VAE tiled encode 偏慢，可评估非 tiled 或 TRT。占比小，优先级低。
- **Triton RoPE**：已集成（§3），实测 ~3%，compute-bound 下基本可忽略。

---

## 6. 变更清单（本次）

- 新增 `groot/vla/model/dreamzero/modules/flashdreams_rope_kernel.py`（vendored，Apache-2.0）
- 修改 `groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py`
  （opt-in Triton RoPE，默认关闭，原路径为回退）
- 新增 `scripts/benchmark/benchmark_inference_speed.py`（DiT-only 速度基准）
- 新增 `scripts/benchmark/benchmark_full_pipeline.py`（端到端全流程分阶段计时，见 §4.5）
- 新增本文件 `docs/FLASHDREAMS_INFERENCE_OPTIMIZATION.md`

> 默认行为不变；只有显式 `export DREAMZERO_TRITON_ROPE=True` 才启用 Triton RoPE。
> 建议在 GPU 上先跑 `benchmark_inference_speed.py --triton-rope`（内置正确性自检），
> 确认数值与加速后，再在实际推理服务中开启。

---

## 7. 重点优化路线：量化 + TransformerEngine（进行中）

micro-op（Triton RoPE）对这个 16.48B 的 compute-bound 模型几乎无收益（GEMM 主导）。
真正的大头在 **attention 后端 + 权重精度**。路线收敛为两步：**① 启用 TE → ② FP8 量化**。
（滚动 KV cache、干掉 CFG 暂不做。）

### 7.1 Step 1：启用 TransformerEngine（已完成集成）

**背景**：之前 benchmark 反复打印 `Transformer Engine is not available. Falling back to FA2 backend.`，
原因是 conda env `dreamzero` 里**根本没装 `transformer_engine`** —— 即 `ATTENTION_BACKEND=TE`
被静默降级成 FA2，线上 server 很可能也是如此。

**TE 显卡要求**：TE 本体（cuDNN fused attention，bf16/fp16）需要 Ampere(SM80)+；
**FP8 需要 Hopper(SM90)或 Ada(SM89)+**。当前是 **H100(SM90)→ FP8 完全支持**。

**安装**（env 在共享存储 `/mnt/beegfs`，登录节点装好，GPU 节点直接可用）：
```bash
export CUDA_HOME=/usr/local/cuda-12.8           # 匹配 torch 2.8.0+cu128
export PATH=$CUDA_HOME/bin:$PATH
SP=$(python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
export CUDNN_PATH=$SP/nvidia/cudnn               # pip nvidia-cudnn-cu12 自带头文件
export CPATH=$SP/nvidia/cudnn/include:$CPATH
export LIBRARY_PATH=$SP/nvidia/cudnn/lib:$LIBRARY_PATH
export NVTE_FRAMEWORK=pytorch MAX_JOBS=16
pip install --no-build-isolation 'transformer_engine[pytorch]==2.10.0'   # 必须 pin 2.10.x
```
核心 `transformer_engine_cu12` 是预编译 wheel；只有 `transformer_engine_torch`（PyTorch 绑定）
针对 torch 2.8 源码编译（约 12 分钟）。

> **版本必须 pin `==2.10.0`（重要）**：仓库 `modules/cudnn_attention.py` 通过 `_TE_VER`
> 适配 `fused_attn_fwd` 的参数，只覆盖到 **TE 2.10**（`>= (2,8)/(2,9)/(2,10)`）。
> TE **2.11+ 改了 `fused_attn_fwd` 签名**（在 `NVTE_QKV_Layout` 后新增 `q_format`/`kv_format`
> 两个 `NVTE_QKV_Format` 参数并多了一个 bool），装 2.16 会直接报
> `TypeError: fused_attn_fwd(): incompatible function arguments`。
> 如果将来要升级 TE，必须同步给 `cudnn_attention.py` 补 `_TE_VER >= (2,11)` 的参数分支。

**运行时坑（重要）**：TE 的 `.so` 按 soname 去 dlopen `libcudnn_graph.so.9` 等，需要
`nvidia/*/lib` 在 **`LD_LIBRARY_PATH`**（必须在进程启动前设好）。否则 `import transformer_engine`
抛 `OSError`。已做三层处理：
1. **conda activate.d 钩子**（永久、benchmark+server 都受益）：
   `envs/dreamzero/etc/conda/activate.d/zzz_te_nvidia_ld.sh`，每次 `conda activate dreamzero`
   自动把 `nvidia/*/lib` 加进 `LD_LIBRARY_PATH`。
   → **当前已激活的会话需要重新 `conda deactivate && conda activate dreamzero`**（或直接
   `source` 该脚本）才生效。
2. **benchmark 自愈**：`benchmark_inference_speed.py::_ensure_nvidia_libs_loadable`，当
   `--attention-backend TE` 且路径缺失时，自动补 `LD_LIBRARY_PATH` 并 `os.execv` 重启一次
   （`DREAMZERO_LD_REEXEC=1` 防死循环）。无需手动 export 也能跑。
3. **防崩溃回退**：`wan2_1_attention.py` 顶层 `import transformer_engine` 的 `except` 由
   `ModuleNotFoundError` 放宽到 `(ImportError, OSError)`，TE 装了但路径没设也只是回退 FA2，
   不再整体崩溃。

**验证 TE 真生效**：再跑 benchmark 时**不应再出现** `Falling back to FA2` 警告；
也可：`LD_LIBRARY_PATH` 设好后 `python -c "import groot.vla.model.dreamzero.modules.wan2_1_attention as a; print(a.TRANSFORMER_ENGINE_AVAILABLE)"` 应为 `True`。

**下一步（待 GPU 上实测）**：跑 `python scripts/benchmark/benchmark_inference_speed.py --compile`，
对比启用 TE 前后的 per-block 延迟，确认 cuDNN fused attention 的收益。

### 7.1.1 实测：TE(bf16) 相比 FA2 无加速（预期）

H100、`--compile`、320x176：

| 模式 | FA2 (steady) | TE bf16 (steady) |
|---|---|---|
| normal per-block (8 calls) | ~634 ms | ~631 ms |
| action_only per-block | ~192 ms | ~200 ms |

**结论：bf16 下 TE 的 cuDNN fused attention ≈ FlashAttention-2，速度基本持平。**
原因：16.48B 模型是 **GEMM-bound**，attention 只占小头；换 attention 后端不动 GEMM。
**TE 的真正价值是作为 FP8 的前置**（FP8 GEMM/attention 必须走 TE）。

### 7.2 Step 2：FP8 量化（已实现 benchmark 路径）

H100 原生 FP8 tensor core，对 GEMM-bound 的 DiT 通常 1.5–2x。依赖 TE（Step 1）。

**关键点**：`fp8_autocast` **只对 TE 自己的模块（`te.Linear`）生效**，对普通 `nn.Linear`
不起作用。所以必须把 DiT 的 `nn.Linear` 换成 `te.Linear` 才能拿到 FP8 GEMM。

**benchmark 已实现**（`benchmark_inference_speed.py`）：
- `--fp8`：把 **`model.blocks`(40 个 transformer 层)** 里 in/out 都是 16 倍数的
  `nn.Linear` 递归换成 `te.Linear`（`_swap_linear_to_te`，权重原样拷贝），并用
  `te.fp8_autocast` 包住去噪 forward。覆盖 self-attn 的 q/k/v/o、cross-attn 的 q/k/v/o、
  FFN 两层（最大的 GEMM）；**time/text embedding、head 等小层保持 bf16**（形状不规则、
  且 FP8 收益微乎其微）。attention 本身仍走 bf16（TE cuDNN）——FP8 主要收益在 GEMM。
- **行对齐 padding**：TE FP8 要求 `prod(shape[:-1]) % 8 == 0` 且 `shape[-1] % 16 == 0`，
  但 DiT 序列长度不规则（如 video 440 + action 24 + state 1 = 465）。`_Fp8PaddedLinear`
  把行数零填充到 16 的倍数、算完切回（Linear 逐行独立 → 数值精确，零行不影响 amax）。
  否则会报 `AssertionError: FP8 execution requires ... divisible by 8 ... 16`。
- `--fp8-recipe {current,delayed}`：默认 `current`（`Float8CurrentScaling`，每次算 amax，
  对 cudagraph 友好、适合推理）；`delayed` 为 amax 历史方案。
- 对齐要求：FP8 需要 in/out 都是 16 的倍数。当前配置 `dim=5120`、`ffn_dim=13824` 均满足；
  不满足的小层（如 state 相关）自动跳过、保持 bf16。

**怎么跑（建议顺序）**：
```bash
# 1) 先不带 --compile，测纯 FP8 GEMM 收益（FP8 + cudagraph 易出问题，先隔离）
python scripts/benchmark/benchmark_inference_speed.py --fp8
# 2) 作为对照，同样不带 compile 的 bf16
python scripts/benchmark/benchmark_inference_speed.py
# 3) 如果 1) 正常，再试 FP8 + compile
python scripts/benchmark/benchmark_inference_speed.py --fp8 --compile
```

**实测（H100, 320x176, eager 无 compile）**：

| eager（无 compile） | bf16 | FP8 (current) |
|---|---|---|
| normal per-call | ~167 ms | **358 ms（×2.1 慢）** |
| action_only per-call | ~77 ms | **173 ms（×2.2 慢）** |

**FP8 在 eager 下反而慢 2 倍。** 原因：batch=1、token 很少（normal ~465、action_only ~25），
处于 **launch/overhead-bound** 区间，GEMM 本身很小；FP8 每层额外的 amax + cast→fp8 + 反量化，
× 480 层、eager 下未融合，开销远超省下的 GEMM 时间。**FP8 只有在 compute-bound + 量化 op
被融合（compile/CUDA graph）时才赢。**

**FP8 + `--compile` 的坑**：`te.Linear.forward` 被 TE 用 `torch.compiler.disable` 包了，
`fullgraph=True` 直接报 `torch._dynamo.exc.Unsupported: Skip inlining torch.compiler.disable()'d
function`。处理：**`--fp8` 时自动改用 `fullgraph=False`**（降级为 graph break，te.Linear 走自己的
融合 FP8 kernel，其余 op 仍 compile/cudagraph）。这样能跑出数，但 te.Linear 的 launch 开销仍在。

> 要让 FP8+TE 真正提速，最终很可能需要把整个 block forward（含 te.Linear）用
> **TE `make_graphed_callables` / 手动 `torch.cuda.graph`** 捕获成 CUDA graph（按 KV-cache 各
> 形状分别 capture），彻底消除 launch 开销。这是更大的改动，待 `--fp8 --compile` 的数确认必要性后再做。
> 注意：batch=1/小序列下，FP8 理论上限也只有 ~1.3–1.5x（bf16+compile 79ms → 乐观 ~55ms）。

### 7.2.1 实测：`--fp8 --compile`（fullgraph=False）= 死胡同

实跑日志里刷了**几千条** `torch/cuda/graphs.py: UserWarning: The CUDA Graph is empty`。
原因：`reduce-overhead` 用 cudagraph，但 FP8 下每个 `te.Linear` 都 graph-break，把图切成一堆
**夹在 te.Linear 之间的空片段** → cudagraph 捕获到的全是空图（既无收益又疯狂刷屏）。
结论：**torch.compile 无论 fullgraph True/False 都没法把 `te.Linear` 塞进 cudagraph**，
FP8 想提速只能走「整体 CUDA graph 捕获」。

### 7.2.2 `--cudagraph`：手动整体捕获 steady-state（已实现）

不走 torch.compile，直接用 `torch.cuda.graph` 把 **steady-state 的一整次去噪调用**
（normal=`num_cfg_passes` 个 forward，action_only=1 个）整体 capture，再 replay 计时：

1. 先跑 fill 阶段（只 commit），把 KV cache 填到 cap（capped）；
2. 用固定地址的静态输入构造该次去噪调用；
3. 在 **side stream** 上 warmup（让 cuBLAS/cuDNN 选 kernel + FP8 amax 稳定，capture 前提）；
4. `torch.cuda.graph` capture，然后 replay 多次计时（只测 steady-state）。

对 bf16/FP8 都适用，可拿到 **graphed-bf16 vs graphed-fp8** 的公平对比。capture 若因
`_forward_inference` 里有不可捕获的 op（CPU sync / 数据依赖分支）失败，会**自动降级为 eager
steady-state 计时并打印失败原因**，据此再缩小捕获范围。

```bash
# graphed bf16 baseline（steady-state）
python -u scripts/benchmark/benchmark_inference_speed.py --cudagraph 2>&1 | tee cg_bf16.log
# graphed FP8
python -u scripts/benchmark/benchmark_inference_speed.py --cudagraph --fp8 2>&1 | tee cg_fp8.log
```

**首跑遇到的两个不可捕获点(已修)**:

1. `_forward_blocks` 里 `embodiment_id = torch.tensor([0], device=...).repeat(B)` —— 字面量
   `[0]` 触发 host→device 拷贝,capture 时报 `operation not permitted when stream is capturing`。
   (torch.compile 能跑是因为 inductor 把常量折叠了;手动 capture 走 eager 就触发真拷贝。)
   **修法**:改成 `torch.zeros(B, dtype=torch.long, device=...)`(全零,值完全一致,纯 device op)。
2. TE 的 cuDNN fused attention 用了 graph 不安全的 RNG offset,报
   `Offset increment outside graph capture encountered unexpectedly`。
   **修法**:`--cudagraph` 时强制把 attention 切到 `torch`(SDPA,dropout=0 完全 capture-safe)。
   这不影响 FP8 对比——attention 两种精度下都走 bf16,FP8 只在 `te.Linear`(GEMM)里,与
   attention backend 无关。

> capture 一旦中途失败会污染 CUDA 上下文,后续 eager 也会连锁报错,所以失败时直接打印根因并中止该 mode。

### 7.2.3 手动捕获 te.Linear 也走不通,改用 torchao(最终方案)

手动 `torch.cuda.graph` 逐个拔钉子后(embodiment H2D、TE attn RNG、inference_mode、输出生命周期),
仍在 replay 阶段 **段错误(exit 139),且时好时坏**。用 `compute-sanitizer memcheck` 一查:
**0 errors,且 replay 在 sanitizer 下完整跑通**。结论:

> 模型 kernel 本身完全能在 CUDA graph 下运行(sanitizer 端到端通过);崩溃纯粹是**手搓
> `torch.cuda.graph` + caching allocator 的显存复用**冲突(录进图的显存被释放后被复用,replay 踩野指针;
> sanitizer 改变分配行为把它掩盖了)。手动管这个生命周期太易错,不值得继续。

**改用 torchao**(`--fp8-backend torchao`,默认):用
`torchao.quantization.quantize_(blocks, Float8DynamicActivationFloat8WeightConfig())`,底层是
PyTorch 原生 `torch._scaled_mm`,**对 torch.compile 友好、不 graph-break**。于是 FP8 GEMM 直接进到
**bf16 已经跑通的 `--compile`(reduce-overhead)cudagraph** 里——不用手动捕获、不碰 TE attention、
没有显存生命周期 bug。fullgraph 保持 True(仅 `--fp8-backend te` 才退回 False)。

```bash
# 安装:pip install torchao（本仓库 env 已装 torchao 0.17.0）
python -u scripts/benchmark/benchmark_inference_speed.py --compile        # bf16 baseline
python -u scripts/benchmark/benchmark_inference_speed.py --compile --fp8   # fp8 (torchao), 同一条 compile 路径
```

> 注:torchao 0.17 对 torch 2.8 会打印 "Skipping import of cpp extensions" 告警——float8 走核心
> `torch._scaled_mm`,不依赖该 cpp 扩展,可忽略。`te` 后端与手动 `--cudagraph` 路径保留作对照。

**待验证 / 后续**：
- 速度：对比 FP8 vs bf16 的 per-block 延迟，确认 H100 上的实际加速比。
- 数值：当前 benchmark 是随机权重只看速度；上真实权重后需校验 FP8 vs bf16 的**动作误差**
  （必要时把敏感层留 bf16、或用 delayed scaling + 更长 amax 历史 / 校准）。
- compile 协同：FP8 + `reduce-overhead`(cudagraph) 可能因 amax buffer 变化而不稳；
  若报错，退回不带 compile，或改用 current scaling / 调整 compile mode。
- attention FP8：进一步可评估 FP8 attention（更激进，需改 `cudnn_attention` 路径），收益/风险更大。

---

## 8. Few-step 蒸馏（8 步 → 4 步）：怎么做 / 难度

DiT 去噪占每步 70~84%，把去噪步数从 8 降到 4 ≈ **2×**，是收益最大的一条。但它是**训练侧**改动。

### 8.1 现状
- 当前模型本身**已经是 CausVid 风格蒸馏的产物**（少步 + 因果分块），推理侧用
  `NUM_DIT_STEPS` + `dit_step_mask`（`wan_flow_matching_action_tf.py` L225–238）控制：
  16 个 scheduler step 里只有被 mask 选中的若干步真正跑 DiT。
- **仓库内没有蒸馏训练器**（没有 DMD / self-forcing / critic 的训练 loop）；只有「已蒸好的权重」+ 推理跳步。
- `dit_step_mask` 只预置了 **5/6/7/8** 步的 mask；`NUM_DIT_STEPS=4` 会落到 else 分支 → 退化成 16 步全跑（**不是 4 步**）。

### 8.2 先做最便宜的验证（半天，无需训练）
在投入真正的蒸馏前，**先试纯推理侧降步看质量能否接受**：
1. 给 `dit_step_mask` 加一条 4 步的 mask（4 个 True，位置参考现有 5/6/7/8 的分布，首步必须 True）。
2. 跑真实权重，在你的评测集上比对 **动作误差 / 成功率**（不是看 loss，是看 rollout 质量）。
3. 若质量可接受 → **白捡 ~2×**，无需训练；若明显退化 → 才需要 8.3 的重训。
   （当前模型对跳步有一定容忍度，所以这步很可能能省下一部分。）

### 8.3 真正的 few-step 蒸馏（研究级，工作量大）
若 8.2 不够，需要训一个 4 步 student。主流做法（择一）：
- **DMD / DMD2（Distribution Matching Distillation）**：student 生成样本，用一个「fake-score」critic
  网络估计 student 分布的 score，与 teacher（你现在的多步模型）的 score 做分布匹配；
  student 与 critic 交替更新（类 GAN 的两网络训练）。
- **CausVid / Self-Forcing**：在**自回归因果**设定下做少步蒸馏（与 DreamZero 的因果分块最契合，
  当前模型大概率就是这一脉）；self-forcing 让 student 在自己生成的历史上训练，缓解 train/infer 偏差。
- FlashDreams 直接用上游已蒸好的模型，**不含蒸馏训练代码**——所以参考实现要去
  CausVid / Self-Forcing / DMD 的官方训练仓库移植。

**需要的东西**：teacher（现有模型，冻结）+ 一个 critic/fake-score 网络（通常是 DiT 的副本）+
训练数据（视频+动作）+ 不小的 GPU 预算 + 一套 rollout 质量评测。

**难度评估**：⚠️ **不是改 config 能搞定的**，属于研究级训练任务。主要风险：
1. 训练稳定性（两网络交替，易崩）；
2. **动作质量保持**（VLA 比纯视频更敏感，去噪步数砍太狠动作会抖/漂）；
3. 需要把蒸馏 loop 接进现有训练框架（数据/分布式/checkpoint）。

**建议路线**：先做 8.2（便宜、可能直接够用）→ 不够再考虑 8.3，且优先 **CausVid/Self-Forcing**
（与因果分块架构最匹配），并把「动作误差」作为主指标而非视频质量。
