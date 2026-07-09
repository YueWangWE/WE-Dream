# RTC server 在 RTX 5090 (Blackwell) 上 `NUM_DIT_STEPS=4` 随机 SIGSEGV —— 故障分析

> **✅ 已解决（2026-07，实测坐实，见文末 §8）**。最快配置（`torch.compile` + CUDA Graph +
> fp8 + step4 + RTC stride-1）现已在 5090 上全程零 SIGSEGV 跑通，稳态 RTC 单次 ~0.4s。
> **最终根因是三个独立问题叠加**（缺任一都会在 warmup SIGSEGV）：
> 1. **triton `sm_120a` codegen bug**：为消费级 Blackwell 生成了它没有的 tensor-memory(tcgen05) 指令
>    → 任意 triton kernel 运行期随机段错误。**升级 torch 到 2.11 也没修**（triton 3.4 和 3.6 都带这个 bug）。
> 2. **inductor 符号形状推理(sympy) 深递归撑爆默认 8MB C 栈** → `_inductor/sizevars.py` 段错误。
> 3. 上一轮调试临时加的 **`faulthandler.dump_traceback_later(90s)`** 看门狗，慢编译时遍历超深栈 dump 自身段错误。
>
> 下文 §1–§7 是**最初（torch 2.8 时）的排查记录**，其"升级工具链即可根治"的结论**已被 §8 修正**
> （升级是必要但不充分，真正修复见 §8）。

---

## 1. 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090（32GB，compute capability **12.0 / sm_120 / Blackwell**）|
| 驱动 | 580.159.03（CUDA driver API 13.0）|
| torch | 2.8.0+cu128 |
| triton | 3.4.0 |
| torchao | 0.17.0 |
| transformer-engine | 2.10.0（`ATTENTION_BACKEND=TE`）|
| flash-attn | 2.8.3.post1 |
| 系统 CUDA | 同时装 12.8 与 13.0（`ldconfig` 缓存里只有 `libcudart.so.12`）|
| 主机内存 | 62GB RAM + 95GB swap（充足，非瓶颈）|
| 对照机 | H100（sm_90）—— 同代码全程正常 |

> 启动命令见文末 **§8.6 最终启动命令**（区分 5090 / H100）。

## 2. 症状

- 普通 server（`g1_sonic_server.py`，默认 `NUM_DIT_STEPS=8`）：正常。
- RTC server + `NUM_DIT_STEPS=8`：正常。
- RTC server + `NUM_DIT_STEPS=4`：**随机 `SIGSEGV`（exitcode -11）**，可能在普通 warmup、也可能在 RTC warmup 的某一步，位置飘。
- H100 上同代码全部正常。

## 3. 复现与实验矩阵

用完全相同的启动命令逐项改变编译/显存策略，实跑得到四种结果：

| # | 配置 | 结果 | 崩溃/关键位置 |
|---|---|---|---|
| A | cudagraph **trees ON**（原状） | `SIGSEGV` | `torch/_inductor/cudagraph_trees.py` `add_function`（图录制阶段）|
| B | 关 cudagraph **trees**（保留独立 cudagraph）| 干净 `CUDA OOM` | 私有池随 RTC shape 变体增长，撑爆 32GB（`53 MiB free` 时挂）|
| C | **全关 cudagraph**（保留 inductor codegen）| `SIGSEGV`（显存够，余 ~4GB）| `torch/_inductor/scheduler.py:2574 compute_ancestors` → `_ordered_set.py __ior__`（**codegen 阶段**）|
| D | **完全 eager**（`DISABLE_TORCH_COMPILE=1`）| ✅ **全程跑通，服务启动** | 无。`after warmup peak=26.38GB / reserved=27.10GB`，服务在 `127.0.0.1:5000` 正常监听 |

关键铁证：**实验 D（eager）在实验 C 崩溃的完全相同位置（RTC warmup Call 6）顺利通过**，并跑完 6 次普通 + 31 次 RTC warmup，成功 `Starting G1 Sonic server`。

## 4. 根因分析

### 4.1 定位链条

1. A/B/C 三种编译配置在 **torch.compile 的不同阶段**（cudagraph 录制、inductor 调度/codegen）都崩，
   而 D（完全不编译）**一切正常**。
2. eager 下模型 forward、TE/flash-attn/torchao 的 fp8 kernel、VAE/T5/CLIP、RTC stride-1 逻辑全部执行且不崩。
3. 因此崩溃的**唯一共同因子 = inductor 编译过程**（codegen + cudagraph capture）。

结论：**`torch 2.8` 的 inductor 在 sm_120(Blackwell) 上做图编译时会随机 SIGSEGV**。这是工具链（torch/triton 对 Blackwell 的早期支持）问题，不是本仓代码问题。

### 4.2 为什么 `step=4` 崩而 `step=8` 不崩

`NUM_DIT_STEPS` 只改 `dit_step_mask`（哪些调度步真正跑 DiT、哪些复用上一次 velocity）：

- 8 步：`[T,T,T,F,F,F,T,F,F,F,T,F,F,T,T,T]`（最长连续复用 3 步）
- 4 步：`[T,T,F,F,F,F,F,T,F,F,F,F,T,F,F,F]`（出现连续 5 步复用）

mask 改变了 **DiT-graph 与 scheduler-graph 的交替顺序、以及要编译/录制的图组合**，进而改变了踩中 inductor/cudagraph
编译器 bug 的概率。**不是 4 步本身错，是它触发了编译器隐藏 bug 的路径。**

### 4.3 为什么 RTC 更容易崩、为什么"随机"

RTC warmup 会覆盖大量不同 `current_start_frame` / KV 长度 / commit 相位的 shape（31 个 call），
每个都可能触发一次新的图编译 / cudagraph 录制。**编译次数越多、图越多样，撞上编译器 bug 的概率越高**，
落点也随之飘忽——表现为"随机，可能普通 warmup、也可能 RTC 某一步"。

### 4.4 为什么 H100 没事

H100 是 sm_90，inductor / triton 对它的 codegen 路径成熟稳定；Blackwell(sm_120) 在 torch 2.8 时期属早期支持。

### 4.5 显存的次要作用（重要但非根因）

5090 只有 32GB，本就贴着上限：

- 实验 C（cudagraph 全关）峰值 alloc≈28.8GB；实验 D（eager）峰值仅 **26.38GB**，均可容纳。
- 实验 B（关 trees）之所以 OOM，是因为**关掉 trees 后每个 shape 各开独立 cudagraph 私有池、不共享**，
  RTC 众多变体让私有池不断膨胀（3.11→3.43GB）最终撑爆——这是 trees 的共享池设计被破坏所致，是**次生问题**。
- A（trees ON）的段错误发生在 cudagraph 录制，**部分**可能是"录制时显存耗尽 → capture 不抛异常而直接段错误"，
  与编译器不稳定叠加。

所以显存是"雪上加霜"，真正的根是编译器。`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 能把碎片
从 1.70GB 降到 373MB、明显缓解显存，但无法阻止编译器段错误。

## 5. 解决方案（按"保留最快配置"的目标排序）

### 方案一（根治、保留速度）：升级工具链

把 torch/triton 升级到对 Blackwell 支持成熟的版本（如 torch 2.9+/2.10 + 匹配的 triton/cuda）。
这可消除 inductor 在 sm_120 的编译段错误，**同时保留 `torch.compile` + cudagraph + step4 的全部加速**。
注意需同步校验 `transformer-engine 2.10`、`torchao`、`flash-attn` 与新 torch 的兼容矩阵。

### 方案二（低成本先试，可能保留速度）：串行编译

`TORCHINDUCTOR_COMPILE_THREADS=1`（关闭 inductor 并行编译 worker 子进程池）。
若段错误与"CUDA 已初始化后再 fork/并行编译 worker"的交互有关，串行编译可能规避，且**保留编译+cudagraph 加速**。
成本低、值得优先实测；不保证有效。

配套可叠加：
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（治碎片）、`DISABLE_CUDAGRAPH=1`（先只保 inductor 融合、去掉 cudagraph 这一崩溃面，速度介于全编译与 eager 之间）。

### 方案三（仅应急、放弃速度）：eager 回退

`DISABLE_TORCH_COMPILE=1`。功能完整、不再崩，但失去所有编译加速（RTC 每步从 ~0.15s 退化到 ~0.8s），
**违背 RTC 初衷，仅作临时保底**。

## 6. 本次改动（代码）

最终采用**最小侵入**方案：不引入编译封装层，`torch.compile` 调用全部保持原样
（`mode="reduce-overhead", fullgraph=True, dynamic=False`），只在一个中心位置补 triton。

- `groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py`：模块顶层
  新增 `_patch_triton_sm120()` 并在 import 时调用，回填 triton PR #9734（幂等，
  triton 已带修复则 no-op）。所有推理入口都经此模块，因此覆盖 server / rtc / benchmark。
- `start.sh`：`ulimit -s 1048576`（大栈）+ `TORCHINDUCTOR_CACHE_DIR`（持久化编译缓存）。
- `scripts/serve/g1_sonic_server_rtc.py`：移除临时 `faulthandler(90s)` 看门狗。
- 以上仅影响**推理/serving**，**不影响训练**。

## 7. 附：关键堆栈

实验 C（cudagraph 全关）崩溃线程（codegen 阶段）：

```
torch/utils/_ordered_set.py:140 __ior__
torch/_inductor/scheduler.py:2574 compute_ancestors
torch/_inductor/scheduler.py:2091 _init
torch/_inductor/graph.py:2234 codegen
...
wan_video_dit_action_casual_chunk.py:2142 _forward_inference
action_head/wan_flow_matching_action_tf.py:1917 _lazy_joint_video_action_rtc_stride1
action_head/wan_flow_matching_action_tf.py:2744 warmup_compile_rtc
scripts/serve/g1_sonic_server_rtc.py:857 main
```

实验 A（trees ON）崩溃（cudagraph 录制阶段）：

```
torch/_inductor/cudagraph_trees.py add_function / cudagraphify / deferred_cudagraphify
modules/wan_video_vae.py:969 encode
action_head/wan_flow_matching_action_tf.py encode_image / lazy_joint_video_action / warmup_compile
```

实验 B（关 trees）OOM：

```
torch.OutOfMemoryError: Tried to allocate 20.00 MiB. 31.32 GiB total, 53 MiB free.
28.86 GiB allocated by PyTorch, 3.43 GiB in private pools (CUDA Graphs).
```

实验 D（eager）成功：

```
[Warmup-RTC] ✓ RTC warmup complete! 31 calls in 25.8s.
[mem] after warmup (real total peak): alloc=24.05GB peak=26.38GB reserved=27.10GB
Starting G1 Sonic server on port 5000 / Binding websocket server to 127.0.0.1:5000
```

---

## 8. 最终根因与解决（2026-07 实测坐实，修正 §5 的假设）

§5 猜"升级工具链即可根治"。实测发现：**升级 torch 是必要但不充分的**，真正要同时解决三件事。
坐实过程：换到 `torch 2.11.0+cu128`（triton 3.6）后 **仍然 SIGSEGV**，逐层剥离才定位全部三因。

### 8.1 三个独立根因（缺任一都会在 warmup 段错误）

| # | 根因 | 证据 | 修复 |
|---|---|---|---|
| 1 | **triton 为消费级 Blackwell 发 `sm_120a`**。`sm_arch_from_capability(120)` 返回 `sm_120a`，但 GeForce 无 "a" 变体 → ptxas 生成卡上不存在的 tensor-memory(tcgen05) 指令 → **任意 triton kernel 运行期非确定性 SIGSEGV**（triton PR #9734 / pytorch #178367）。**torch 2.8 的 triton 3.4 和 torch 2.11 的 triton 3.6 都有此 bug，升级 torch 不带修复。** | `triton.compile(dot, target=sm120)` 出的 PTX 含 `.target sm_120a` + `tcgen05`；基础 matmul/fp8 compile 反而正常（不触发该指令），DiT/VAE 复杂 kernel 才崩 | 回填 PR #9734 一行：`suffix = "a" if capability>=90 and capability!=120 else ""`。代码里由 `wan_flow_matching_action_tf._patch_triton_sm120()` **import 时自动 monkeypatch**（幂等；triton 重装也不丢） |
| 2 | **inductor 符号形状推理(sympy) 深递归撑爆默认 8MB C 栈** → SIGSEGV。 | faulthandler 抓到主线程崩在 `torch/_inductor/sizevars.py: statically_known_true`；`ulimit -s 8192`(默认) 崩在 VAE，`ulimit -s 1048576`(1GB) 顺利过 VAE | 启动前 `ulimit -s 1048576`（写进 `start.sh`） |
| 3 | **临时 `faulthandler.dump_traceback_later(90, repeat=True)`**（上一轮为抓 hang 加的）。慢冷编译时每 90s 遍历极深编译栈做 dump，**遍历超深栈自身触发 SIGSEGV** → 表现为"都卡在 90s、位置飘"。 | 崩溃点在 VAE/DiT/T5 之间飘、且**每次都恰好在 `Timeout (0:01:30)!` 之后**；移除后 warmup 一路通过 | 从 `scripts/serve/g1_sonic_server_rtc.py` 删除该诊断块 |

> 为什么"随机、位置飘"：#1 是非确定性坏 codegen，#3 的 dump 在任意慢编译点触发——两者叠加使崩溃落点不固定。
> 为什么 `step=4` 比 `step=8` 更容易崩、RTC 比普通更容易崩：见 §4.2/§4.3，本质是**编译的图/shape 越多样，撞上 #1/#2/#3 的概率越高**。

### 8.2 最终环境与配置

**5090 现在用的是新建的 `dreamzero_bw` 环境（不是 H100 那套旧 `dreamzero`）。** 两者对比：

| 项 | 旧环境 `dreamzero`（H100 生产 / INFERENCE_OPTIMIZATION_SUMMARY 那套） | 新环境 `dreamzero_bw`（5090 / 本文档） |
|---|---|---|
| conda env | `dreamzero` | `dreamzero_bw` |
| torch | 2.8.0+cu128 | **2.11.0+cu128** |
| triton | 3.4.0（发 `sm_120a`，5090 上 SIGSEGV）| 3.6.0 **+ §8.1#1 一行补丁**（发 `sm_120`）|
| **attention** | **TE**（transformer-engine，`ATTENTION_BACKEND=TE`）| **FA2**（`flash-attn 2.8.3.post1` 源码编译匹配 torch 2.11）|
| torchao | fp8 dynamic（`_scaled_mm`）| 0.17.0，同样 fp8 dynamic（`_scaled_mm`）|
| 启动 | fp8 全开 | fp8 全开 + `ulimit -s 1048576` + `TORCHINDUCTOR_CACHE_DIR`（见 `start.sh`）|

关于 **TE vs FA**：新环境里 **TE import 失败**（transformer-engine 是按旧 torch/cuDNN ABI 编的，torch 2.11 下动态链接不匹配），代码里 `wan2_1_attention.py` 的 `except (ImportError, OSError)` 会**自动回退到 FA2**，所以 5090 现在**实际走 FA2**。这不影响数值/精度，且 `INFERENCE_OPTIMIZATION_SUMMARY.md §1.2` 实测 **TE 与 FA2 速度无差异**（模型非 attention-bound，是 GEMM 主导），因此不必为 5090 再去折腾编译匹配 torch 2.11 的 TE。

### 8.3 实测结果（5090, action_only, step4, RTC stride-1）

```
[Warmup] ✓ torch.compile warmup complete! 6 calls compiled in 1267.0s.
[Warmup-RTC] ✓ RTC warmup complete! 31 calls compiled in 1181.0s. RTC inference is now at full speed.
[mem] after warmup (real total peak): alloc=24.05GB peak=26.32GB reserved=27.04GB
websockets.server: server listening on 127.0.0.1:5000
```

- **零 SIGSEGV**：6 次普通 + 31 次 RTC warmup 全通（RTC 正是原来随机崩的路径）。
- **显存**：peak 26.32GB / reserved 27.04GB，32GB 5090 留 ~4GB 余量。
- **代价**：首次**冷编译 warmup 慢**（~40min，各 RTC shape 单独编译）。已设 `TORCHINDUCTOR_CACHE_DIR`
  持久化编译缓存（注意：换 env / 换步数是独立 cache，各自还要冷编译一次）。

### 8.3.1 新旧环境 A/B 实测（同一台 5090，稳态 Call 6 / RTC 尾段，口径一致）

服务端每次推理打印 `Time taken: Total … VAE … KV Cache … Diffusion(N steps) …`，取 warmup 稳态那一次：

| 指标（稳态） | 旧环境 `dreamzero` torch2.8+TE **step8** | 新环境 `dreamzero_bw` torch2.11+FA2 **step4** |
|---|---|---|
| **普通路径整条调用 Total** | **1.50s** | **0.32s** |
| ├ Diffusion（去噪循环）| 0.26s / **8 步** ≈ **33ms/步** | 0.14s / **4 步** ≈ **35ms/步** |
| ├ KV Cache Creation | **1.18s** | **0.11s** |
| ├ VAE + Text/Image enc | ~0.06s | ~0.06s |
| **RTC 服务路径 单次调用** | **~0.3–0.4s** | **~0.2–0.3s** |

结论（回答"step4 为何没比 step8 快一倍"）：

1. **每步 DiT 几乎相同**（33 vs 35 ms/步）→ **torch 2.11 + FA2 相对 torch 2.8 + TE 没有 per-step 回归**；
   之前一度以为的"2× 变慢"是把非稳态数当稳态看错了。
2. **RTC 服务路径上 step4（~0.2s）确实比 step8（~0.35s）快**，约 1.3–1.5×，**不是 2×**：一次 RTC 调用里
   去噪只占一部分，其余是 **每次都要做的固定开销**（VAE encode 新帧、commit 帧的 image encode、latent 预处理、
   launch/py 开销），不随去噪步数缩放。砍一半步数只省了 ~0.12s 去噪 → 总时从 ~0.35 降到 ~0.22。
3. **普通（非 RTC）路径上新环境 step4（0.32s）远快于旧环境 step8（1.5s）**，但主因不是步数，而是
   **KV Cache Creation 从 1.18s 降到 0.11s（~10×）**——torch 2.8→2.11 在 fp8 KV cache / `_scaled_mm` 路径上的提升。
   RTC 服务路径每次不重建 KV（复用滚动上下文），所以那 1.18s 不会每次都付——这也解释了为什么你记忆里
   "旧环境 step8 也是 ~0.4s"：那是 **RTC 路径**的数，不是普通路径的 1.5s。

> **为什么之前一度报"新环境 step4 也要 0.4s / Diffusion 0.26s"**：那是**首次冷编译那次 run 的单点读数**
> （main-warmup Call 6，cudagraph replay / CPU dispatch 尚未完全稳定），不是真正的稳态。这次重测跨多次连续
> 稳态调用（RTC Call 23–31 全是 ~0.2s、main Call 6 = 0.32s / Diffusion 0.14s）才是准的。**新环境 step4 从来没有
> 真的变慢，是当时那个数读高了。**

### 8.4 复现 / 注意

1. `conda activate dreamzero_bw` 后 `bash start.sh`（已含 `ulimit -s` 和缓存目录）。
2. triton 补丁由代码 import 时自动打（`wan_flow_matching_action_tf._patch_triton_sm120()`）；
   若换 env 或重装 triton，确认 `sm_arch_from_capability(120)=="sm_120"`。
   （另：`dreamzero_bw` 的 site-packages triton 也已直接改好那一行，双保险。）

### 8.5 新环境 `dreamzero_bw` 从零搭建命令（5090 / Blackwell）

实测装好的版本：`python 3.11.15 / torch 2.11.0+cu128 / triton 3.6.0 / torchao 0.17.0 /
flash-attn 2.8.3.post1`，GPU `RTX 5090`。关键 gotcha：**flash-attn 必须从源码编译**匹配 torch 2.11 的 ABI
（没有现成 wheel）；**TE 不用装**（预编 TE 的 C++ 扩展 `transformer_engine_torch.so` 在 torch 2.11 下
`undefined symbol` 加载失败，代码会自动回退 FA2）。

```bash
# 1) 建环境
conda create -n dreamzero_bw python=3.11 -y
conda activate dreamzero_bw

# 2) torch 2.11 + cu128（自带 triton 3.6.0；注意用 cu128，不要 cu130）
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128

# 3) torchao（fp8 dynamic 走 _scaled_mm，cpp 扩展加载失败的 warning 无害）
pip install torchao==0.17.0

# 4) flash-attn 从源码编译（MAX_JOBS 别太大，16 会把内存打爆；4 稳）
MAX_JOBS=4 NVCC_THREADS=2 pip install flash-attn==2.8.3.post1 --no-build-isolation

# 5) 仓库依赖（按仓库 requirements / setup 安装，略）

# 6) triton sm_120a 补丁：代码 import 时自动打，无需手动。
#    如需手动确认/固化到 site-packages：
python - <<'PY'
from triton.backends.nvidia import compiler as tc
print("before:", tc.sm_arch_from_capability(120))   # 未打补丁会是 sm_120a
PY
#    若为 sm_120a，可直接改 site-packages 里那一行（幂等，双保险）：
#      triton/backends/nvidia/compiler.py 内
#      suffix = "a" if capability >= 90 else ""
#    改成：
#      suffix = "a" if capability >= 90 and capability != 120 else ""

# 7) 起服务（内含 ulimit -s / cache 目录 / fp8 全开 / step4 / RTC stride-1）
bash start.sh
```

### 8.6 最终启动命令

#### 5090 / Blackwell —— 必须用新环境 `dreamzero_bw` + 下面这套（`start.sh` 原样）

**那两行 `ulimit -s` / `TORCHINDUCTOR_CACHE_DIR` 是 5090 必需的**（缺 `ulimit` 会在 inductor
编 VAE 时 SIGSEGV，见 §8.1#2）。triton 补丁由 import 自动打。直接 `conda activate dreamzero_bw && bash start.sh`，`start.sh` 内容即：

```bash
ulimit -s 1048576                                   # 1GB 栈：inductor 符号形状深递归需要
export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/dreamzero/inductor

CUDA_VISIBLE_DEVICES=0 NUM_DIT_STEPS=4 RTC_STRIDE1=1 PYTHONPATH=. \
python -m torch.distributed.run --standalone --nproc_per_node=1 \
    scripts/serve/g1_sonic_server_rtc.py \
    --port 5000 --host 127.0.0.1 --enable-dit-cache --include-neck \
    --model-path ./checkpoints/dz_g1sonic_0422_latentpretrain/checkpoint-6000 \
    --warmup-mode action_only \
    --fp8 --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding --fp8-kv-cache
```

#### H100 / sm_90 —— 旧环境 `dreamzero`，**不需要**那两行配置

H100 是 sm_90，不踩 triton `sm_120a`（补丁对 sm_90 是 no-op，留着无害）、也不需要大栈 / 缓存目录。
`conda activate dreamzero` 后直接跑纯命令即可：

```bash
CUDA_VISIBLE_DEVICES=0 NUM_DIT_STEPS=4 RTC_STRIDE1=1 PYTHONPATH=. \
python -m torch.distributed.run --standalone --nproc_per_node=1 \
    scripts/serve/g1_sonic_server_rtc.py \
    --port 5000 --host 127.0.0.1 --enable-dit-cache --include-neck \
    --model-path ./checkpoints/dz_g1sonic_0422_latentpretrain/checkpoint-6000 \
    --warmup-mode action_only \
    --fp8 --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding --fp8-kv-cache
```

> 区别只在最前面那两行:5090 必须加 `ulimit -s 1048576` + `TORCHINDUCTOR_CACHE_DIR`;H100 不用。
> server 命令本身两台机器完全一样。
