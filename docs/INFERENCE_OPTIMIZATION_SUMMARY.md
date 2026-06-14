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