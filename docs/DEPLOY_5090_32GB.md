# DreamZero 推理部署到 RTX 5090 (32GB)：目标、现状与路线图

> 本 doc 是新目标下的主文档(2026-06 重启)。早期对 FlashDreams / TE / FP8 提速的探索
> 记录在 `docs/FLASHDREAMS_INFERENCE_OPTIMIZATION.md`,本 doc 复用其结论但不再以"提速"为唯一目标。
>
> **⚠️ 历史记录说明（2026-06）**：下文提到的 **Triton RoPE 优化已实测确认无收益**（RoPE 占比极小，
> ~3%），相关代码已全部从仓库移除。文中保留的 RoPE 行/小节仅作历史记录，不代表当前代码状态。

---

## 1. 目标(重新定义)

把 DreamZero 这个 **16.48B 参数**的 VLA DiT 模型跑在 **单张 RTX 5090（32GB）** 上,优先级:

1. **【必须】塞进 32GB 显存** —— 这是硬门槛,不达成则无法部署。
2. **【主要】`action_only` 模式的推理提速** —— 实际部署用的就是这个模式(跳过 video 生成)。
3. 普通 `normal` 模式不是部署重点(但作为对照保留)。

非目标:多卡、训练侧改动(蒸馏另算)、normal 模式极致提速。

---

## 2. 硬约束：先算显存账


| 项          | bf16 (2 B/参)  | fp8 / int8 (1 B/参) | int4 (0.5 B/参) |
| ---------- | ------------- | ------------------ | -------------- |
| 16.48B 权重  | **≈ 33.0 GB** | ≈ 16.5 GB          | ≈ 8.2 GB       |
| 能否裸放进 32GB | ❌ 连权重都放不下     | ✅ 留 ~15GB 给激活/KV   | ✅ 留 ~24GB      |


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


| 文件                                                          | 类型  | 内容                                                                                                                                | 对新目标的价值          |
| ----------------------------------------------------------- | --- | --------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| `groot/.../modules/flashdreams_rope_kernel.py`              | 新增  | vendored FlashDreams Triton RoPE kernel                                                                                           | 低(RoPE 占比极小,~3%) |
| `groot/.../modules/wan_video_dit_action_casual_chunk.py`    | 改   | ① opt-in Triton RoPE(默认关);② 两处 `embodiment_id` 改 `torch.zeros`(去掉 host→device 拷贝,CUDA-graph 可捕获)                                  | ②是无副作用小修,保留      |
| `groot/.../modules/wan2_1_attention.py`                     | 改   | TE import 的 `except` 放宽到 `(ImportError, OSError)` + 打印 fallback 原因                                                                | 健壮性,保留           |
| `scripts/benchmark/benchmark_inference_speed.py`            | 新增  | 推理测速 benchmark:`--compile/--fp8/--fp8-backend{torchao,te}/--cudagraph/--mode{normal,action_only,both}`;steady-state 计时;报告 peak 显存 | **核心工具**,继续用     |
| `…/envs/dreamzero/etc/conda/activate.d/zzz_te_nvidia_ld.sh` | 新增  | 把 pip 的 NVIDIA 库加进 LD_LIBRARY_PATH(TE 用)                                                                                          | TE 相关,价值随 TE 降低  |
| `docs/FLASHDREAMS_INFERENCE_OPTIMIZATION.md`                | 新增  | 早期探索记录                                                                                                                            | 历史参考             |


> 注:`scripts/train/submit_hand_pretrain_fsdp2.sh` 的改动不是本工作产生的。

---

## 4. 已验证的结论(省得重复踩)

测试配置:H100,batch=1,resolution 320×176,nfpb=2,8 DiT steps,steady-state,`--compile`(reduce-overhead cudagraph)。


| 优化                                   | normal (steady, ms/denoise-call) | action_only         | 结论                                                                                       |
| ------------------------------------ | -------------------------------- | ------------------- | ---------------------------------------------------------------------------------------- |
| bf16 baseline                        | 79.66                            | 25.06               | 基准                                                                                       |
| Triton RoPE                          | ~同 (-3%)                         | —                   | RoPE 占比太小,放弃                                                                             |
| TE attention (bf16)                  | ~同                               | —                   | 非 GEMM-bound,无加速                                                                         |
| **FP8 dynamic act+weight** (torchao) | 74.78 (**-6%**)                  | 32.67 (**+30% 更慢**) | 见下                                                                                       |
| FP8 (TE te.Linear + 手动 CUDA graph)   | —                                | —                   | 死路:手搓 cudagraph 显存生命周期 bug,replay 段错误;`compute-sanitizer` 证明模型 kernel 本身没问题,纯 harness 问题 |


**为什么 dynamic FP8 没用 / action_only 反而更慢**:batch=1 + 短序列下模型**不是 GEMM-compute-bound**。

- normal:M(token 数)≈465,轻度 compute-bound,FP8 省的算力被"动态激活量化(cast + amax)"开销吃掉 → 只 -6%。
- action_only:M≈25,GEMM 是 memory/launch-bound,FP8 的激活量化开销 > 省下的算力 → **-30%(更慢)**。

**对新目标的启示**:

- 既然瓶颈不在 GEMM 算力,"用 fp8 tensor core 提速"对 action_only 无意义甚至有害。
- 原本推测 **weight-only 量化**对小 M 既省显存又提速(读权重减半)。⚠️ **此推测已被阶段 A 实测推翻**
(见 §5 阶段 A 实验结果分析):本工具链(torch 2.8 + torchao 0.17,缺融合 kernel)下 weight-only **反而最慢**。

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

### 阶段 A 实验结果分析（2026-06，H100，`--compile`，`--mode action_only`）

测量口径已修正:`reset_peak_memory_stats()` 在 build+quantize+compile **之后**调用,所以
"常驻权重"= reset 后 `currently allocated`(≈纯权重),"推理 peak"= 之后的真实推理峰值,
**不再被一次性的 bf16 建模峰值(~33GB)污染**。


| 方案                           | 常驻权重         | 推理 peak      | 速度 (steady, ms/denoise-call) |
| ---------------------------- | ------------ | ------------ | ---------------------------- |
| **bf16**                     | 33.06 GB     | 37.16 GB     | **25.04** ⚡ 最快               |
| **fp8 dynamic** (act+weight) | **16.83 GB** | **20.94 GB** | **28.04** (+12%)             |
| **fp8 weight_only**          | **16.84 GB** | **20.84 GB** | **49.43** (+97% 🐌)          |


**显存(两个目标之一,达标 ✅)**

- 两种 fp8 把常驻权重 **33 → ~16.8 GB(对半砍)**,推理 peak **37 → ~21 GB**。
- DiT 这块稳进 32GB,留 ~11GB 给 T5/CLIP/VAE + KV。两种 fp8 省的显存一致(都只压权重)。

**速度(出乎意料,纠正前面的推测)**

- bf16 25ms 最快;dynamic 28ms(+12%,可接受);**weight_only 49ms(≈2× bf16,最慢)**。
- **weight_only 为何最慢**:日志里 `Skipping import of cpp extensions`(torchao 0.17 不兼容
torch 2.8 的 cpp 扩展)→ 没有融合的"fp8 权重 dequant + GEMM" kernel。于是每次 forward 先把 fp8
权重**解量化成完整 bf16 再做 bf16 GEMM**,这个 dequant 未融合 → 总显存流量比直接 bf16 还多 → 更慢。
**这是工具链缺 kernel 的问题,不是 weight-only 本质慢**;换 torch≥2.11 + 带 cpp 扩展的 torchao,
weight-only 大概率回到 ≈bf16 或更快。
- dynamic 走核心算子 `torch._scaled_mm`(不依赖 cpp 扩展)→ 正常工作,只比 bf16 慢 12%。

**阶段 A 当前结论**

- **DiT 侧赢家 = fp8 dynamic**:16.83 GB + 28ms(显存减半、速度仅 -12%),同时满足"塞进 32GB"和"可接受速度"。
- weight_only 暂不可用(工具链所致),但保留——若后续升级 torch/torchao,它可能成为更优解(尤其配合 int8/int4)。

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

- [x] benchmark 加 `--fp8-mode {dynamic,weight_only}` + `reset_peak_memory_stats` 修正显存测量。
- [x] H100 上测 bf16 / dynamic / weight_only(见 §5 阶段 A 实验结果分析)。→ **dynamic 暂为 DiT 侧赢家**。
- [ ] **阶段 A.2 扩大量化范围**:目前只量化 480 block linear,权重已到 16.8GB;评估把 embedding/head 也纳入
  对显存/精度的影响。
- [ ] **阶段 A.3 评估 int8/int4 weight-only**:为给 T5/CLIP/VAE 腾显存。⚠️需先解决工具链(见下)。
- [ ] **工具链**:torch 2.8 + torchao 0.17 缺 cpp 扩展 → weight-only / int4 慢或不可用。评估升级
  `torch>=2.11` + 对应 torchao,看 weight-only 是否回到 ≈bf16(若是,它在低比特上更有优势)。
- [ ] **阶段 A.4 量化加载**:实现 meta/分块加载→量化→上卡,使 5090 不必先建 33GB bf16。
- [ ] **阶段 C**:5090(sm_120)实机 + 整条 pipeline(含 T5/CLIP/VAE)显存账。

---

## 附录：量化概念速查

### A. 网络里有哪几类"数"


| 类别                 | 是什么                                            | 训练        | 推理                       |
| ------------------ | ---------------------------------------------- | --------- | ------------------------ |
| **权重 weights**     | 模型参数 `W`,训练学出、固定不变(本模型 16.48B)                 | bf16      | bf16 → 量化为 fp8/int8/int4 |
| **激活 activations** | 推理时数据流过每层产生的**中间结果**(上层输出=下层输入),每次 forward 都不同 | bf16      | bf16 → 可量化为 fp8          |
| 梯度 / 优化器状态         | 只在训练时存在                                        | bf16/fp32 | ❌ 无                      |


输入**数据**(图像 uint8、state bf16)基本不被量化;所谓"量化"主要指**权重**(必量),以及可选的**激活**。

### B. 量化做了什么(数学)

1. 算 scale:`s = max(|x|) / 该低精度最大值`;2. 量化:`q = round(x/s)` 存低精度;3. 用时反量化:`x' ≈ q×s`(有舍入误差)。

矩阵乘 `Y = X@W` 量化后:把 `X`/`W` 压低精度算,再用 scale 还原。省的是**权重字节 + 显存搬运带宽 +(若 tensor core 支持)算力**。

### C. 量化谁 / scale 何时算

- **weight-only**:只量化 `W`,`X` 保持 bf16;算时把 `W` 反量化回 bf16 再 bf16 GEMM。→ 省权重显存+带宽,**不省算力,无激活量化开销**。
(⚠️ 若缺融合 kernel,dequant 未融合 → 反而更慢,见阶段 A 实测。)
- **weight + activation(dynamic)**:`W`、`X` 都量化成 fp8,用 fp8 tensor core 真·fp8 GEMM。→ **算力翻倍,但每次 forward 现场量化 `X`(算 scale+cast)有开销**。
- scale 时机:**dynamic** 每次 forward 现场算激活 scale(灵活,有开销);**static** 提前校准固定 scale(快,需校准);**权重 scale 只算一次**(权重固定)。

### D. 为什么 batch=1/小 M 下结论会反直觉

- `action_only` 的 GEMM 行数 M≈25 极小 → **memory/带宽-bound**,不是算力-bound。
- dynamic:省的算力≈被激活量化开销抵消 → 仅略慢于 bf16。
- weight-only:理论上省带宽该更快,但本工具链缺融合 dequant kernel → 实测最慢(可修)。

