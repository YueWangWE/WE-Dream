# DreamZero 推理部署到 RTX 5090 (32GB)：目标、现状与路线图

> 本 doc 是新目标下的主文档(2026-06 重启)。早期对 FlashDreams / TE / FP8 提速的探索
> 记录在 `docs/FLASHDREAMS_INFERENCE_OPTIMIZATION.md`,本 doc 复用其结论但不再以"提速"为唯一目标。

---

## 1. 目标(重新定义)

把 DreamZero 这个 **16.48B 参数**的 VLA DiT 模型跑在 **单张 RTX 5090（32GB）** 上,优先级:

1. **【必须】塞进 32GB 显存** —— 这是硬门槛,不达成则无法部署。
2. **【主要】`action_only` 模式的推理提速** —— 实际部署用的就是这个模式(跳过 video 生成)。
3. 普通 `normal` 模式不是部署重点(但作为对照保留)。

非目标:多卡、训练侧改动(蒸馏另算)、normal 模式极致提速。

---

## 2. 硬约束：先算显存账

| 项 | bf16 (2 B/参) | fp8 / int8 (1 B/参) | int4 (0.5 B/参) |
|---|---|---|---|
| 16.48B 权重 | **≈ 33.0 GB** | ≈ 16.5 GB | ≈ 8.2 GB |
| 能否裸放进 32GB | ❌ 连权重都放不下 | ✅ 留 ~15GB 给激活/KV | ✅ 留 ~24GB |

**关键结论:bf16 权重(33GB)本身就超了 32GB,所以"权重低比特量化"是入场券,不是优化项。**

实测旁证(H100,benchmark,`--compile`):
- bf16 全程 peak ≈ **37.97 GB**;torchao fp8 dynamic peak ≈ **33.85 GB**。
- ⚠️ **这两个 peak 数字是误导的**:benchmark 先建完整 bf16 模型(~33GB)再 `quantize_`,而
  `max_memory_allocated()` 是进程历史最高水位 → 已被建模那一步钉在 ≥33GB,**反映不出量化后的真实占用**。
- 已修:在 build+quantize+compile **之后**调用 `torch.cuda.reset_peak_memory_stats()`,并打印 reset 后的
  `currently allocated`(≈常驻权重)。重跑后 `peak GPU memory` 才是真实推理 footprint,
  `currently allocated` 才是"权重能否塞进 32GB"的关键数。
- 5090 实机不能"先建 33GB bf16 再量化"(会 OOM)→ 必须**量化加载**(阶段 A.4)。

---

## 3. 现状：已完成的代码改动清单

| 文件 | 类型 | 内容 | 对新目标的价值 |
|---|---|---|---|
| `groot/.../modules/flashdreams_rope_kernel.py` | 新增 | vendored FlashDreams Triton RoPE kernel | 低(RoPE 占比极小,~3%) |
| `groot/.../modules/wan_video_dit_action_casual_chunk.py` | 改 | ① opt-in Triton RoPE(默认关);② 两处 `embodiment_id` 改 `torch.zeros`(去掉 host→device 拷贝,CUDA-graph 可捕获) | ②是无副作用小修,保留 |
| `groot/.../modules/wan2_1_attention.py` | 改 | TE import 的 `except` 放宽到 `(ImportError, OSError)` + 打印 fallback 原因 | 健壮性,保留 |
| `scripts/benchmark/benchmark_inference_speed.py` | 新增 | 推理测速 benchmark:`--compile/--fp8/--fp8-backend{torchao,te}/--cudagraph/--mode{normal,action_only,both}`;steady-state 计时;报告 peak 显存 | **核心工具**,继续用 |
| `…/envs/dreamzero/etc/conda/activate.d/zzz_te_nvidia_ld.sh` | 新增 | 把 pip 的 NVIDIA 库加进 LD_LIBRARY_PATH(TE 用) | TE 相关,价值随 TE 降低 |
| `docs/FLASHDREAMS_INFERENCE_OPTIMIZATION.md` | 新增 | 早期探索记录 | 历史参考 |

> 注:`scripts/train/submit_hand_pretrain_fsdp2.sh` 的改动不是本工作产生的。

---

## 4. 已验证的结论(省得重复踩)

测试配置:H100,batch=1,resolution 320×176,nfpb=2,8 DiT steps,steady-state,`--compile`(reduce-overhead cudagraph)。

| 优化 | normal (steady, ms/denoise-call) | action_only | 结论 |
|---|---|---|---|
| bf16 baseline | 79.66 | 25.06 | 基准 |
| Triton RoPE | ~同 (-3%) | — | RoPE 占比太小,放弃 |
| TE attention (bf16) | ~同 | — | 非 GEMM-bound,无加速 |
| **FP8 dynamic act+weight** (torchao) | 74.78 (**-6%**) | 32.67 (**+30% 更慢**) | 见下 |
| FP8 (TE te.Linear + 手动 CUDA graph) | — | — | 死路:手搓 cudagraph 显存生命周期 bug,replay 段错误;`compute-sanitizer` 证明模型 kernel 本身没问题,纯 harness 问题 |

**为什么 dynamic FP8 没用 / action_only 反而更慢**:batch=1 + 短序列下模型**不是 GEMM-compute-bound**。
- normal:M(token 数)≈465,轻度 compute-bound,FP8 省的算力被"动态激活量化(cast + amax)"开销吃掉 → 只 -6%。
- action_only:M≈25,GEMM 是 memory/launch-bound,FP8 的激活量化开销 > 省下的算力 → **-30%(更慢)**。

**对新目标的启示**:
- 既然瓶颈不在 GEMM 算力,"用 fp8 tensor core 提速"对 action_only 无意义甚至有害。
- 但 action_only 是 **memory/带宽-bound** → **weight-only 量化**(只压权重、不动激活、不掉速)既**省显存**又**可能对小 M 提速**(读权重字节减半)。**这正好同时命中我们的两个目标。**

---

## 5. 路线图(怎么做)

### 阶段 A：先把"能塞进 32GB"打通(必须)
1. **weight-only 量化对比**:在 benchmark 加 `--fp8-mode {dynamic,weight_only}`,测
   `Float8WeightOnlyConfig` 的 (a) action_only 速度、(b) peak 显存。预期:速度不降甚至升,显存继续降。
2. **扩大量化范围**:目前只量化 480 个 block linear,peak 仍 33.85GB。需要把更多权重纳入
   (embedding/head 视精度影响而定),目标把权重压到 ≤ ~16GB。
3. **更低比特**:若 fp8(1B/参)后仍紧张,评估 **int8 / int4 weight-only**(torchao
   `Int8WeightOnlyConfig` / int4)。⚠️ 风险:torchao 0.17 在 torch 2.8 下**跳过了 cpp 扩展**,
   int4/int8 的部分 kernel 可能不可用 → 需实测验证,必要时升级 torch 或换量化实现。
4. **量化加载(部署关键)**:5090 上**无法先建 bf16(33GB)再量化**(建模就 OOM)。需要
   "load → 量化 → 上卡"或直接加载量化权重的路径。当前 benchmark 在 H100 上先建 bf16 再量化,
   只能测"量化后"的速度/显存,**不能验证 5090 上能否加载**。这条要单独做。

### 阶段 B：action_only 提速(主要)
1. 以 weight-only 量化后的 action_only 为基线,确认 `--compile`(reduce-overhead cudagraph)收益。
2. 评估 action_only 路径上还有没有显存/带宽可省(KV cache dtype、cross-attn cache 等)。
3. (可选,训练侧)去噪步数蒸馏 8→4 ≈ 2x —— 收益最大但要重训,单列。

### 阶段 C：5090 实机验证
1. 在真实 5090(sm_120 Blackwell)上验证:torch 2.8+cu128 是否支持 sm_120、torchao fp8/int 是否可用。
2. 端到端跑 `g1_sonic_server.py`(含 VAE/encoder,不只是 DiT),确认整体显存 ≤ 32GB。

---

## 6. 待验证 / 风险

- **torchao 0.17 + torch 2.8**:cpp 扩展被跳过,fp8(走 `torch._scaled_mm`)可用;int4/int8 的
  自定义 kernel **可能不可用**,需实测。可能要 `pip install torch>=2.11` 或换量化方案。
- **sm_120 (5090 Blackwell)**:需确认 torch/cu128 与 torchao 在该架构上的 fp8/fp4 支持。
- **量化加载**:32GB 上不能先建 bf16,需要 meta-device/分块加载 + 量化的部署路径(阶段 A.4)。
- **数值精度**:目前 benchmark 用随机权重只看速度/显存;上真实 ckpt 后必须校验量化对**动作输出**的误差。
- **VAE / 图像编码器等**:benchmark 只测 DiT denoise,真实部署整条 pipeline 的显存还要单独算。

---

## 7. 立即的下一步

1. 给 benchmark 加 `--fp8-mode {dynamic,weight_only}`(默认 dynamic 保持现状)。
2. 在 H100 上测四组,锁定方向:
   ```bash
   # action_only：dynamic vs weight-only，看速度 + 显存
   python -u scripts/benchmark/benchmark_inference_speed.py --compile --fp8 --fp8-mode dynamic     --mode action_only
   python -u scripts/benchmark/benchmark_inference_speed.py --compile --fp8 --fp8-mode weight_only --mode action_only
   ```
3. 据结果决定:weight-only 是否同时满足"提速 + 省显存";再推进阶段 A.2/A.3(扩大范围 / 更低比特)。
