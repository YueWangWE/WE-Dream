# Real-Time Chunking (RTC) — DreamZero

Real-Time Chunking（Black 等人，*"Real-Time Execution of Action Chunking Flow
Policies"*）允许我们在当前 action chunk **还没执行完**时就提前开始去噪**下一个** chunk，
同时通过 soft-mask inpainting guidance 保证前后两个 chunk 在重叠区域上的一致性。本文档
记录 DreamZero 里的实现。

本次第一版范围：**仅 action-only、openloop**（server + 测试 client，报告 action L1 vs GT）。
真机异步推理系统**尚未接入**。

---

## 1. 模型配置（取自 ckpt，不是默认 yaml）

读自 `dreamzero_g1_sonic_throw_trash_wan/checkpoint-14500`：

| 参数 | 值 | 含义 |
|---|---|---|
| `num_frame_per_block` | 2 | 一次推理 = 1 个 block = **2 个 latent frame** |
| `num_action_per_block` = `action_horizon` (H) | 24 | ⇒ **12 个 action = 1 个 latent frame** |
| `num_frames` | 33 | ⇒ 一共 9 个 latent frame |
| `local_attn_size` | `max_chunk_size(4)*nfpb(2)+1 = 9` | KV 窗口；`cf≥9` ⇒ 回绕/清空 |
| `num_inference_steps` | **16**（在 head 里硬编码，**不是** config 里的 4） | 去噪步数 |
| `action_dim / max_state_dim` | 80 / 45 | 带 neck 的版本 |
| flow-matching 约定 | `x0 = x_t − σ·v`，σ: 1→0 | **和 Psi0 完全一致** |

正常推理时 KV cache 的推进正好是 `1 → 3 → 5 → 7 → 9 → 清空` 的模式（位置 0 是 init frame，
之后 4 个 stride-2 的 block）。

---

## 2. 算法：ΠGDM prefix guidance（J≈I 近似）

因为 flow-matching 约定和 Psi0（`predict_action_with_rtc_flow`）一致，guidance 的数学
可以直接搬过来。在 action 去噪循环里，对当前 noisy chunk `x_t` 和模型输出的速度
`v = flow_pred_cond_action`：

```
pred_x0 = x_t − σ_t · v                       # σ_t = sample_scheduler_action.sigmas[step]
error   = (prev_actions − pred_x0) · W        # W = soft mask，见下
inv_r2  = (σ_t² + (1−σ_t)²) / σ_t²
c       = clamp( σ_t / (1−σ_t) )              # nan_to_num(posinf=guidance_weight)
g       = clamp( c · inv_r2 , max=guidance_weight )
v       = v − g · error                       # 修正后的速度，再送入 scheduler.step
```

soft mask `W`（`_create_soft_mask(H, d, s)`），`d`=inference_delay，`s`=execution_horizon：

```
W_i = 1                              i < d              (冻结前缀，已经 commit 的部分)
    = c_i·(e^{c_i}−1)/(e−1)          d ≤ i < H−s        (soft 重叠区，指数衰减)
    = 0                              i ≥ H−s            (自由区 / 全新的 action)
```

### 为什么不用 autograd（和 Psi0 的区别）

Psi0 的 `predict_action_with_rtc_flow` 用 `torch.autograd.grad` 算了精确的 ΠGDM Jacobian
项 `∂pred_x0/∂x_t`。**我们这条部署路径做不到**：DiT 的 `_forward_blocks` 被
`torch.compile`（cudagraph）+ fp8 量化，并且跑在 `torch.inference_mode()` 下，这些都不支持
反向传播。所以我们用标准的 **J≈I 近似**（`pinv_correction ≈ error`），即丢掉去噪器的
Jacobian 项。除此之外符号/尺度和 Psi0 完全一致。如果以后需要一条可微的 eval 路径，可以再加
一个 flag 走精确 Jacobian 的变体。

`prev_actions` 不经过网络传输：模型内部保存**上一次的归一化预测**（`_rtc_prev_action_norm`），
并按 `s` 左移，使 `new_chunk[0:H−s]` 对齐 `prev_chunk[s:H]`（`_rtc_build_target`）。这样就
不用在 client 端对 action 做 (反)归一化。

---

## 3. 推理加速：DiT 去噪步数 与 RTC warmup

下面的数值用**方案 C**（§4）测得，作为整套推理基础设施的代表；stride-1（§5）的绝对数值见
§5，但"4 步 ≈ 8 步"和 warmup 的结论对两种 KV 方案通用。

### DiT 步数（`NUM_DIT_STEPS`）

调度器固定跑 `num_inference_steps = 16` 步，但 DiT 只在 `dit_step_mask` 为 True 的 index 上**真正重算 velocity**，其余步复用上一次的 velocity（仍然做 `scheduler.step`）。真正的 DiT 计算次数由环境变量 `NUM_DIT_STEPS` 控制（在**模型初始化时读一次，改它必须重启 server**）：

| `NUM_DIT_STEPS` | DiT 计算步 | mask（16 位）|
|---|---|---|
| 4 | 4 | idx 0,1,7,12 |
| 5 / 6 / 7 / 8（默认） | 5/6/7/8 | 见 `wan_flow_matching_action_tf.py` |
| 其它 | 16（全跑）| 全 True |

**开环实测（方案 C，throw_trash episode_000000，H=24 d=10 s=12）：4 步 ≈ 8 步。**
commit 步 = 刷新 KV 的步、非commit 步 = 复用旧 KV 的步（含义见 §4/§5）；commit/非commit 的
loss 按逐步属性在 executed 区间统计，full-chunk 是整块 24-action 口径。

| L1 / MSE | 8步 gw=0 | 4步 gw=0 | 8步 gw=5 | 4步 gw=5 |
|---|---|---|---|---|
| full-chunk L1   | 0.013861 | 0.013550 | 0.014371 | 0.014024 |
| full-chunk MSE  | 0.001566 | 0.001528 | 0.002059 | 0.001988 |
| commit 步 L1    | 0.010701 | 0.010317 | 0.015648 | 0.015807 |
| commit 步 MSE   | 0.000313 | 0.000308 | 0.002698 | 0.002679 |
| 非commit 步 L1  | 0.015611 | 0.015171 | 0.012605 | 0.011697 |
| 非commit 步 MSE | 0.001922 | 0.001904 | 0.001538 | 0.001362 |
| continuity frozen | 0.013329 | 0.014128 | 0.001477 | 0.000890 |
| jerk/advance      | 0.875    | 0.903    | 0.120    | 0.095    |

耗时（方案 C）：4 步 commit ~0.15s / 非commit ~0.11s；8 步约 1.5~1.6×（~0.24s / ~0.18s）。

* **4 步 ≈ 8 步**：full-chunk / commit / 非commit 的 L1、MSE 差别都在小数点后第 3~4 位（噪声内），
  full-chunk 甚至 4 步略低。所以 8→4 步几乎零精度损失，换 ~1.5× 加速 → **建议 `NUM_DIT_STEPS=4`**
  （锁定前最好多几条 episode / 真机复核）。
* **步数与 guidance 正交**：gw=5 把 continuity frozen 从 ~0.013 压到 ~0.001、jerk/advance 从 ~0.9
  压到 ~0.1，4 步 / 8 步表现一致。
* **注意 commit 步加 guidance 反而变差**（0.0107→0.0156）：这是**方案 C 特有的"guidance 伤
  commit"**（fresh 步被拽向 stale 的上一段预测），正是 stride-1（§5）要从结构上消除的。

### commit / non-commit 耗时一大一小（正常）

commit 步比 non-commit 步多做：① VAE 编码观测帧、② 一次 re-cache 前向（写 KV）。non-commit 步两者全跳过，只跑 action 去噪循环，所以恒定快 ~0.05s。这是方案 C 的预期行为。（stride-1 每步都刷新 KV，所以每步都含这两步、耗时更均匀。）

### RTC 专属 warmup

`warmup_compile`（普通路径）**从不调用 `lazy_joint_video_action_rtc`**，导致 RTC 路径独有的执行配置在头几步才现场编译/录制 cudagraph（表现为首次 1~2s 尖峰）。因此新增 `warmup_compile_rtc`，在 server 启动时（`g1_sonic_server_rtc.py`）跑多个 `current_start_frame` 周期，覆盖：init（单帧，cf=0）、commit（VAE 观测编码 + re-cache）、non-commit（复用 KV、在已写 block 上生成）、满窗口、kv_wrap 重置、wrap 后重填，帧数 1/4，所有 `block_start` 全部走到，与真实 serving 的 shape 完全一致。

**⚠️ 尖峰残留的坑："只走一次"的 cudagraph 不稳定。** 早期 `rtc_calls = 2·num_chunks_to_fill + 4`
（=12）只跑「1 整圈 + 半圈」：`block_start 1~5` 被走**两遍**（wrap 前 + wrap 后），
`block_start 6/7` 只走**一遍**。cudagraph（`reduce-overhead`）对一个 shape 只**录制**一次、
但从没**回放**过时并不算稳定 —— 真机第一次真正跑到它时会**重录**（~3s）。这正是实测里
warmup 之后仍有的现象：serve **step 5(block_start=6)= 3.10s、step 6(block_start=7)= 2.90s**，
其余步 0.14~0.21s；对照 warmup 日志，`block_start 6/7` 恰好是 warmup 里唯一只被走一次的两个。

**修复**：`rtc_calls = 3 · local_attn_size + 4`（=31），跑 ~3 整圈，保证**每个 block_start
（含最高的 6/7）都被走 ≥2~3 遍**。warmup 多花 ~50s，换来真机全程无尖峰。

---

## 4. KV cache 策略 —— "方案 C"（stride-2 commit，绝不改模型内部）

每个 RTC 步世界推进 `s = 12` 个 action = **1 个 latent frame**（半个 block）。但
`num_frame_per_block = 2` 是写死在 block-causal attention / RoPE 里的。为了在**完全不改模型
内部**的前提下保持 in-distribution，KV cache 只在每**第 2 个** RTC 步才真正 *commit* 一个
正常的 stride-2 block：

* `rtc_commit = True`（偶数步）：和正常路径逐字节一致 —— re-cache 上一个 block 观测到的
  latents，在 `current_start_frame` 处生成，然后 `cf += 2`。server 会缓存 client 发来的帧
  并取最后 4 帧，所以 2 个 RTC 步正好凑成一个正常的 4 帧 block。（这也顺带避开了裸喂 2 帧
  VAE 编码会触发的 `videos.shape[2]//4` **除零**问题。）
* `rtc_commit = False`（奇数步）：原样复用 cache，在上一次 commit 的 block 位置
  （`_rtc_last_block_start`）重新规划，**不推进** `cf`。

取舍（已接受）：奇数步的视频 KV 历史最多滞后 1 个 latent frame。但 state（`qpos`/hand）每步
都是最新的，而且 action 的位置是相对 block 的，所以 chunk 依然能正确平移。考虑过的其他方案：
A) stride-1 `cf = 1..9`（最贴合，但需要 OOD 的单帧 block 写入 / 改模型）；B) 每步都 stride-2
（KV 以 2 倍世界速度推进，会漂移）。最终选了 C。

在 KV **窗口回绕**（`cf ≥ 9`）时会重新初始化 cache，但**保留** `_rtc_prev_action_norm`，让
guidance 跨过（模型内部的）窗口重置依然连续；只有真正的新 session（新 prompt / 单帧 init）
才会清空它。

---

## 5. KV cache 策略 —— "stride-1"（每步 commit，单 latent 写入）★ 当前首选

方案 C 里 `rtc_commit=False` 的奇数步复用**滞后 1 个 latent** 的旧 KV，是它 gw=0 时的短板
（必须靠 guidance 修）。**stride-1** 换一个思路：**每一步都刷新 KV**，从结构上消除 stale-KV。

用环境变量 `RTC_STRIDE1=1` 开启（`WanFlowMatchingActionTF.__init__` 读一次，改它需重启
server），走独立方法 `_lazy_joint_video_action_rtc_stride1`，**完全不动方案 C 的代码**。
server / client 协议也**无需改动**。

### 每步流程

1. **VAE 编码成 1 个 latent**：取 server 发来 4 帧里的**最后 2 帧**（本步刚执行的 12 动作窗口），
   `dup×2 → 4 帧`，再 `prepend 一个边界帧 → 5 帧`，VAE 出 2 latent，**取最后 1 个**（丢边界）。
   这和生产路径 `lazy_joint_video_action` 的"prepend + 丢首 latent"约定一致，只是把取的数量
   从 `num_frame_per_block=2` 缩到 1，保证写入的是"4 帧内容 latent"而不是"单帧边界 latent"。
2. **写 1 个 latent 进 KV**：`start_frame = cf-1`，`update_kv_cache=True`，`cf += 1`。
3. **生成动作块（与方案 C 逐行相同）**：在 `block_start = cf` 处生成 `num_frame_per_block=2`
   latent 的噪声块 + 24 动作，`action_attend_to_noisy_video=False`，同样的 ΠGDM guidance。

**相位不变式**（手推已验证）：进入非 init 步时 KV 有 `cf-1` 个 clean latent（相位 `0..cf-2`），
写入相位 `cf-1`（KV→`cf`），在相位 `cf, cf+1` 生成（刚好越过已观测），最后 `cf += 1`。
init 步写 anchor 于相位 0。**wrap 阈值 `cf ≥ local_attn_size-1`（=8）**，保证生成相位 ≤8，
与方案 C 的最大相位一致、绝不越界。

> KV 机制是 append+滚动窗口，`current_start_frame` 只决定 RoPE 相位；action-only 去噪走
> `_forward_action_only_blocks`，**不处理噪声视频**、flat-attend 缓存的 clean latent（无 block
> mask）。所以"生成侧"和方案 C 完全一致，只有"写入侧"从 stride-2 变 stride-1。

### 开环 A/B 结果（throw_trash episode_000000，H=24 d=10 s=12，NUM_DIT_STEPS=4）

**full-chunk L1（只看 full-chunk，不看 executed）**——"原始非 RTC"是整段 24/24 openloop 基线：

| full-chunk L1 | 原始非RTC | 方案C gw=0 | 方案C gw=5 | stride-1 gw=0 | stride-1 gw=5 |
|---|---|---|---|---|---|
| overall | **0.01123** | 0.01355 | 0.01402 | 0.01108 | **0.01079** |
| COMMIT-only | —（无区分）| 0.0108 | —¹ | 0.01086 | 0.01078 |
| NONCOMMIT-only | —（无区分）| 0.0163 | —¹ | 0.01130 | 0.01081 |

¹ 方案 C gw=5 当时只记了 executed 的 commit/noncommit，full-chunk 未单独拆分（overall=0.01402）。

**平滑度 / guidance 指标**

| | 方案C gw=0 | 方案C gw=5 | stride-1 gw=0 | stride-1 gw=5 |
|---|---|---|---|---|
| continuity frozen | 0.014128 | 0.000890 | 0.009363 | 0.000631 |
| jerk/advance | 0.903 | 0.095 | 0.466 | 0.084 |

> 注：stride-1 下 server 忽略 `rtc_commit`，client 的 COMMIT/NONCOMMIT 拆分实际 = **奇/偶
> block_start**（奇=训练对齐，偶=RoPE 半块错位，见下）。

**结论：stride-1 全面胜出，且回到"原始非 RTC 基线"水平。**
* **回到基线**：stride-1 的 full-chunk overall（0.0111 / 0.0108）≈ 原始非 RTC 基线 0.0112，
  且 commit(0.0108) 与 noncommit(0.0113/0.0108) 几乎一致 —— 说明 stride-1 每步都是"基线质量"。
  方案 C 的 overall（0.0135/0.0140）**明显高于基线**，因为它的 noncommit（0.0163）被 stale KV
  拖垮，整段被拉高。
* **没有方案 C 的"guidance 伤 commit"权衡**：方案 C 加 guidance 后 executed-commit 从 0.0103
  恶化到 0.0158（fresh 步被拽向 stale 的上一段预测）；stride-1 因为**每步 KV 都新鲜**，
  guidance 锚定的上一段本身高质量，于是 commit 几乎不动、noncommit 还更好 —— 引导变"免费"。
* **平滑度也更好**：gw=5 下 continuity 0.00063 < C 的 0.00089，jerk/advance 0.084 < 0.095。

### 已知的分布外（OOD）点 —— 都很小，非 bug

把一个 `num_frame_per_block=2` 的模型当 1-latent 步进用，代价集中在**偶数 block_start** 步：

1. **RoPE 半块错位（主因）**。模型有两套 RoPE 时钟并被训练**死锁**成"12 动作 / latent"：
   一个动作块 idx 的 24 个动作放在动作相位 `[24·idx, 24·idx+23]`（`idx=(cf-1)//2`），对应
   视频相位 `2·idx+1`。方案 C 每步视频相位 +2、idx +1，永远落在训练网格上。stride-1 每步视频
   相位 +1，但 `idx` 整除 2、**每两步才 +1**：
   * 奇数 cf（1,3,5,7）：`idx` 与视频相位 `2·idx+1` 完全重合 → 分布内。
   * 偶数 cf（2,4,6）：视频相位又前进 1，但 idx 没动 → 动作时钟比视频时钟**滞后半个块
     （1 latent=12 动作）**。这是训练没见过的 query-key 相对旋转配置，导致偶数步略差。
   影响很小：RoPE 连续平滑，偏移仅半拍；gw=0 偶数步惩罚 ~4%，gw=5 基本消失
   （0.01037 vs 0.01075）。**无法靠调 `cf` 修**（cf 同时驱动视频 freqs 和动作 idx）；要彻底
   消除只能退回 stride-2（=C）或用支持逐帧的模型重训。
2. **块内互注意丢失**（与 1 同根）。方案 C 写 2-latent 块时块内两 latent 互相 attend；stride-1
   每次只写 1 个，看不到"块内伙伴"。写进 KV 的表征略有出入，方向上更"因果"，幅度很小。
3. **偶数步多看一个 clean latent**（RoPE 问题的读取侧另一张脸）。训练里 `idx=i` 配 `2i+1` 个
   clean latent，偶数步会配到 `2i+2` 个（多一个最新观测）—— 对精度反而是好事，但组合 OOD。

其余环节（动作生成/噪声、guidance target 平移 s=12、wrap 机制、CFG/cache 用法）与方案 C
**完全一致**。分块 VAE 重编码是 C/stride-1 共有近似，非 stride-1 独有。**未发现任何 bug**。

### 成本

stride-1 **每步**都做 VAE 编码 + KV 写入（~0.15s/步），而方案 C 只在 commit 步做（0.11/0.15
交替）。平均每步贵 ~30%，真机异步时要计入 inference delay `d`。编译图也略多（`block_start`
取遍 1..7 而非仅奇数），warmup / 显存略高，但 `warmup_compile_rtc` 会自动覆盖全部变体。

### 加速：prompt（T5）缓存

`_lazy_joint_video_action_rtc_stride1` 原本**每步都重跑一次 umT5-xxl 文本编码**（`encode_prompt`），
但 prompt 在一条 task 内是固定的，且模型的 cross-attn K/V 在每个 KV 窗口首帧后就被缓存
（`wan2_1_submodule` 里 `crossattn_cache["is_init"]`：非 init 步直接读缓存、根本不投影 `context`）。
所以一个 wrap 周期 7 步里，prompt_embs 实际只有 wrap 那步的首帧去噪用得到，其余全是白算。

改法（只动 stride-1，在 `self.language` 判定处）：新增 `self._cached_prompt_embs`，仅当
**prompt 变了（`language is None` / `not torch.equal`）或缓存为空**时才重编，其余步直接复用。
对结果**零精度影响**（缓存填进 crossattn 的 K/V 与重算完全一致）。要点：
* prompt 变 → 重编；reset/warmup 会把 `self.language=None`，下次必走 `language is None` 分支强制重编，旧缓存绝不会被用。
* `language_changed` 源自广播的 `data["text"]`，各 rank 同步翻转 → 无 collective 错位。
* `_prepare_text_inputs` 是纯函数、`encode_prompt` 返回新 tensor 下游只读，缓存复用安全。

---

## 6. 代码位置

| 文件 | 改动 |
|---|---|
| `groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py` | 新增 `lazy_joint_video_action_rtc`（方案 C）+ `_lazy_joint_video_action_rtc_stride1`（stride-1，`RTC_STRIDE1=1` 时由前者分发）+ `_create_soft_mask`、`_rtc_build_target`、`_rtc_*` 状态、`warmup_compile_rtc`。正常路径未动。 |
| `groot/vla/model/dreamzero/base_vla.py` | 新增 `lazy_joint_video_action_rtc` 路由。 |
| `groot/vla/model/n1_5/sim_policy.py` | 新增 `lazy_joint_forward_rtc`（归一化 obs → RTC head → 反归一化 action）。 |
| `scripts/serve/g1_sonic_server_rtc.py` | 复制自 `g1_sonic_server.py`；提取 RTC 的 obs flag，`rtc=True` 时路由到 `lazy_joint_forward_rtc`。非 RTC 时回退到 causal 路径。 |
| `scripts/serve/g1_sonic_test_client_rtc.py` | openloop RTC client：12-action 步进，偶数步 commit，step0 发 1 张图、之后每步 2 张，报告 L1 vs GT（full-chunk + executed s=12）。 |
| `GR00T-WholeBodyControl/g1_sonic_client_rtc.py` | **真机 RTC client**（§10）：客户端侧 30Hz 控制环 + 后台 re-plan worker，精确 `image_{W+s}` 时序、自适应 `d`、neck 有/无兼容。硬件 I/O 从 `g1_sonic_client.py` 复用。 |
| `scripts/serve/run_g1_sonic_server_rtc_fp8.sh` | 启动 RTC fp8 server。 |
| `scripts/serve/run_g1_sonic_test_client_rtc.sh` | 启动 RTC openloop client。 |

client 发送的 RTC obs key：`rtc`、`rtc_commit`、`inference_delay`、`execution_horizon`、
`mask_schedule`、`guidance_weight`（都在调用模型前由 server 端 pop 掉）。

---

## 7. 如何运行（openloop）

Server（FP8，flag 和正常启动一致）。openloop 时 client 在同机，用 `BIND_HOST=127.0.0.1`
只绑本地回环，避免公网端口扫描器往 websocket 端口刷被拒握手日志（默认 `0.0.0.0` 是给真机远程 client 用的）：

```bash
# 方案 C（默认）
NUM_DIT_STEPS=4 BIND_HOST=127.0.0.1 FP8_T5=1 FP8_EMB=1 FP8_KV=1 bash scripts/serve/run_g1_sonic_server_rtc_fp8.sh

# stride-1（当前首选，见 §5）—— 仅多加 RTC_STRIDE1=1
NUM_DIT_STEPS=4 RTC_STRIDE1=1 BIND_HOST=127.0.0.1 FP8_T5=1 FP8_EMB=1 FP8_KV=1 bash scripts/serve/run_g1_sonic_server_rtc_fp8.sh
```

启动日志确认有 `rtc_stride1=1`，且 `[Warmup-RTC]` 全部调用（`3·local_attn_size+4`≈31 次）走完、无 traceback。

`d`（dinit）对 openloop 的动力学**没有影响** —— 它只决定 RTC mask 里冻结前缀的长度。真机上再
调它（以及 `guidance_weight`）。

---

## 8. 可视化 guidance 效果（确认 ΠGDM 近似是否 work）

只看 L1 很难判断 guidance 是否真的起作用。client 支持把每个 RTC 步的
**prev→target（上一 chunk 左移 s）** vs **pred（被引导的预测）** vs **GT** 画出来，并标注
mask 的三段（绿 frozen `[0,d)` / 橙 soft `[d,H−s)` / 红 free `[H−s,H)`）。相关参数：
`--viz-dir`（存图目录）、`--viz-steps`（画哪些步，逗号分隔或 `all`，默认 `2,3,4,5,10,11`）、
`--viz-dims`（默认自动选 hand/neck/token 混合维度）。

**验证方式：跑两次对比**（`gw=0` 时 `g=clamp(c·inv_r2, max=0)=0`，flow 不变 = 纯模型输出，
是干净的 no-guidance 基线）：

```bash
# 有 guidance
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/serve/g1_sonic_test_client_rtc.py \
    --host localhost --port 5000 \
    --video-dir ./data/g1_sonic_lerobot_throw_trash/videos/chunk-000/observation.images.head \
    --video-name episode_000000.mp4 --num-chunks 200 \
    --prompt "pick the white toy and turn left and walk and throw it into the trash can" \
    --include-neck --action-only --execution-horizon 12 --inference-delay 10 \
    --guidance-weight 5.0 --viz-dir ./rtc_viz/gw5

# 无 guidance 对照
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/serve/g1_sonic_test_client_rtc.py \
    --host localhost --port 5000 \
    --video-dir ./data/g1_sonic_lerobot_throw_trash/videos/chunk-000/observation.images.head \
    --video-name episode_000000.mp4 --num-chunks 200 \
    --prompt "pick the white toy and turn left and walk and throw it into the trash can" \
    --include-neck --action-only --execution-horizon 12 --inference-delay 10 \
    --guidance-weight 0.0 --viz-dir ./rtc_viz/gw0
```

**判据**：`gw=5` 时 pred（红）在绿色 frozen 段应几乎贴住 target（蓝虚），进入红色 free 段后
自由发散并更贴 GT；`gw=0` 时 frozen 段不会贴。client 末尾还会打印分段数值：
`continuity |pred − shifted_prev|`（frozen 段 gw=5 应显著 < gw=0，即引导强度）和
`accuracy |pred − GT|`（frozen/soft/free 分段）。想看清 soft 过渡段可把 `--inference-delay`
调小（如 `d=4` ⇒ soft 段 `[4,12)` 变宽）。

---

## 9. 待确认 / TODO

已验证（openloop, throw_trash episode_000000）：
* **GDM guidance 有效**：gw=5 把 frozen continuity 从 0.0133 → 0.0015（≈9×），chunk-switch
  jerk 从 0.0126 → 0.0030（≈4×），且不明显损失 GT 精度。
* **KV cache 方案 C 正确 / commit 步 = 原始路径**：严格对齐口径（都是完整 24-chunk）下，
  `full-chunk COMMIT-only` L1 = **0.0108**（4-step, gw=0）vs 原始非 RTC `Overall` L1 = 0.0112，
  持平甚至略好（hand 0.0066 vs 0.0066，token 0.0115 vs 0.0120，neck 0.0167 vs 0.0198）。
  commit 步送图仅采样点不同（RTC `[6,12,18,24]` vs 原始 `[1,8,16,24]`，都锚定最新帧、覆盖同一
  block），不损失精度。对照 `full-chunk NONCOMMIT-only` = 0.0163（gw=0 短板，靠 guidance 修）。
* **non-commit 的"原地重复"风险**：gw=0 时 jerk≈信号幅度（续接很糙，ratio 0.9），gw>0 用
  guidance 显式钉在 C 的续接上（ratio 0.12），从根本上避免 —— 真机必须 gw>0。
* **DiT 4 步 ≈ 8 步**、提速 ~35%（见 §3）。
* **stride-1 > 方案 C（见 §5）**：full-chunk L1 低 ~20%+，且没有"guidance 伤 commit"的权衡，
  continuity/jerk 也更好。唯一 OOD 是偶数步的 RoPE 半块错位，很小且被 guidance 吸收。
  **当前首选：stride-1 + gw=5 + NUM_DIT_STEPS=4，准备上真机验证。**

仍待做：
* **真机验证 stride-1 + gw=5**（进行中）；据真机效果再决定是否需要"支持逐帧 / stride-1 对齐"
  的重训来彻底消除 RoPE 半块错位。
* 多 episode / 真机复核 `NUM_DIT_STEPS=4`、sweep `guidance_weight` 与 `mask_schedule`。
* 真机异步系统（控制循环在 **client** 端）—— **已实现，见 §10**。

---

## 10. 真机部署（异步 RTC，控制逻辑在 client）

### 10.1 为什么 server 不用改

Psi0 的 RTC 把 30Hz 控制环、`A_prev` 平移、delay buffer 都放在 **server**。我们的 server 不同：
每次 `client.infer(obs)` 只跑**一次**（阻塞）推理，而 RTC 的 guidance 平移
（`new[0:H-s]` 追踪 `prev[s:H]`）是 server **内部**用它自己保存的上一段预测
`_rtc_prev_action_norm` 完成的 —— **client 不发 prev action，只发 obs + RTC 参数**。所以整套
控制/计时（30Hz 串流、何时 re-plan、喂哪张图/state、delay buffer）都在 **client**，
`g1_sonic_server_rtc.py` 原样复用、**零改动**。

client 与 server 之间唯一的耦合是**节奏**：server 固定按 `execution_horizon=s` 平移上一段预测，
所以 client **必须每执行 s 个动作就 re-plan 一次**，且喂给它的观测比上一次正好领先 s 个世界动作。
本 client 严格保证这一点（trigger 基于"已发布动作数"而非墙钟，抖动/丢 tick 也不破坏对齐）。

### 10.2 时序 / 图像索引（关键，务必对齐）

30Hz 每个 tick（`t` = 当前 chunk `A_cur` 里下一个要发的动作下标，`A_cur[0]==世界动作 W`）：

1. 若后台 worker 有新 chunk：`A_cur=new; t -= s`（推理期间在旧 chunk overlap 上"烧掉"的 s 个）。
2. 发布 `A_cur[t]`；`t += 1`。
3. **立刻**抓 `(image, state)` 入 buffer。命令发出后要 ~1 个 tick 才真正生效，所以此刻抓到的
   `buffer[-1]` 反映的是**上上个**动作 `A_cur[t-2]`（世界 `W+t-2`）执行后的观测。
4. 当 `t == s+1`：说明刚发布了 `A_cur[s]`（世界 `W+s`），而 `buffer[-1]` 正是执行完
   `A_cur[s-1]` 之后的图（= 世界 `W+s` 的观测，s=12 即"image 12"）。→ 用它触发**一次**后台
   推理，server re-plan 出从世界 `W+s` 开始的新 chunk。
5. sleep 到下一个 tick（相机+发布都算在 tick 预算内，保证 30Hz）。

这就是相对 Psi0 的"+1 tick 修正"：Psi0 在 step() 后直接用**动作前**的图，我们用的是**第 s 个动作
执行完之后**的图 `image_{W+s}`（更准）。每次 re-plan 发 **2 张图**（窗口中点 + 最新），server
（stride-1）复制成 4 张再 VAE 编成 1 个 latent，与 openloop test client 完全一致。

**delay buffer（自适应冻结前缀 `d`）**：每次 swap 后的 `t` 即 `d_real`（推理期间实际烧掉的动作
数≈延迟 ticks）。client 维护一个小 deque，取 `inference_delay = max(deque)`（clamp 到
`[1, min(s, H-s)]`）发给 server 当冻结前缀 —— 让"in-flight 的动作"正好落在被跨 chunk 钉死的
frozen 段里。初值 `d_init=10`。

### 10.2.1 周期性尖峰预测（KV-wrap flag，双 `d` 估计器）

stride-1 每步只 append 一个 latent，但 `cf` 涨到 `local_attn_size-(nfpb-1)`（=8）时会 **wrap**：
server 重新 `encode_image`（CLIP anchor）+ 重建 KV cache，比普通步慢一截 —— 这就是日志里每
~7 步一次的延迟尖峰（6 升 1 尖）。如果把尖峰延迟塞进同一个 deque，会把**每一个**快步的 `d` 也
抬高（多冻结、白白牺牲响应）；反过来若不抬高，尖峰那步就会"冻结太少"→跨 chunk 抖动。

做法（server 预测、client 分流，opt-in 不破坏旧 client）：

- **server**（`g1_sonic_server_rtc.py` `infer`）：本次前向结束后 `current_start_frame` 恰为**下一次**
  进入的 `cf`，据此判 `rtc_next_is_wrap = cf ≥ local_attn_size-(nfpb-1)`。当 client 在 obs 里带
  `rtc_return_meta=True` 时，返回 `{"actions", "rtc_next_is_wrap"}`；否则维持返回裸 ndarray（开环
  测试 client / 旧 client 不受影响）。
- **client**（`g1_sonic_client_rtc.py`）：维护两个估计器 `_Q`（普通，`maxlen=6`）/`_Qw`（wrap，
  `maxlen=3`，初值 `d_max` 保守）→ `d_normal`/`d_wrap`（各取 `max(deque)` clamp 到 `[1, d_max]`）。
  收到 server 的 flag 后记在 `_next_replan_is_wrap`；下次 fire 若命中，就发**更大**
  的 `d_wrap`，且这一步测得的 `d_real` **只进 `_Qw`**，绝不污染 `_Q`。于是快步的 `d` 保持紧凑，尖峰
  那步单独按其真实延迟冻结，抖动被吃掉。`_infer` 同时兼容 dict / 裸 ndarray 两种返回。

### 10.3 neck 有/无两种情况

`--include-neck` 一个开关切全部：相机（ZED neck vs RealSense）、neck pub/sub、obs 的
`observation/neck(2)`、动作布局（80 vs 78：`hand14[+neck2]+token64`）、token 起始下标、freeze。
**server 必须用相同的 `--include-neck` 和对应 ckpt 启动**。硬件 I/O / 协议类全部从非 RTC 的
`g1_sonic_client.py` 直接 import 复用，保证不漂移。

### 10.4 启动命令

进程启动顺序：① 机器人 WBC/deploy（发 state@5557、收 token@5556）② 相机 server（5558，neck 另
5560/5570）③ **policy server（本仓，warmup 完）** ④ 本 client。server 和 client 都在**同一台
5090** 上跑，所以统一用 `127.0.0.1`；端口沿用之前的：policy=5000、token 出=5556、state 入=5557、
相机=5558、neck 出=5570、neck 状态=5560（互不冲突，client 侧全是默认值不用填）。

**端口**都是 client 默认值，不用显式传。

**Server**（直接调 `g1_sonic_server_rtc.py`；**默认=有 neck**，无 neck 去掉 `--include-neck`；
stride-1 首选）：

```bash
CUDA_VISIBLE_DEVICES=0 NUM_DIT_STEPS=4 RTC_STRIDE1=1 PYTHONPATH=. \
python -m torch.distributed.run --standalone --nproc_per_node=1 \
    scripts/serve/g1_sonic_server_rtc.py \
    --port 5000 --host 127.0.0.1 --enable-dit-cache --include-neck \
    --model-path /mnt/beegfs/datasets/psi-brain/boqian_experiment_workspace/dreamzero_g1_sonic_throw_trash_wan/checkpoint-14500 \
    --warmup-mode action_only \
    --fp8 --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding --fp8-kv-cache
```

> 集群相关的 offline/cache/cudart-shim 环境变量（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、
> `TORCHINDUCTOR_CACHE_DIR`、以及为绕开 TE 的 "Multiple libcudart" 而设的 cudart-shim +
> `LD_LIBRARY_PATH`）是**机器相关**的，在 5090 上按你的环境 `export` 一次即可（可从
> `scripts/serve/run_g1_sonic_server_rtc_fp8.sh` 顶部照抄需要的几行）。`NUM_DIT_STEPS`、
> `RTC_STRIDE1` 由 python 直接读取，必须像上面一样前缀在命令里。

**Client**（直接调 `GR00T-WholeBodyControl/g1_sonic_client_rtc.py`；**默认=有 neck**，无 neck 去掉
`--include-neck`）：

```bash
python g1_sonic_client_rtc.py \
    --policy-host 127.0.0.1 --policy-port 5000 --include-neck \
    --prompt "pick the white toy and turn left and walk and throw it into the trash can" \
    --execution-horizon 12 --inference-delay 10 --guidance-weight 5.0 --kv-scheme stride1
```

`--kv-scheme` 必须和 server 一致：stride-1（默认，server 加 `RTC_STRIDE1=1`）或 `optionc`
（server 不加 `RTC_STRIDE1`，client 自动交替 `rtc_commit`）。RTC 旋钮须与训练/openloop 一致：
`H=24`、`s=12`、`gw=5`、`mask=exponential`。**只有 `--inference-delay`（d）是自适应的**（初值
10，运行时按实测 re-plan 延迟取近期最大值）；`s`、`gw`、`mask` 都固定。

---
之前的非rtc的openloop的结果：
INFO:root:  --> L1 Loss vs GT action: 0.010103 (over 24/24 steps)
INFO:root:=== Chunk 43: frames [1033, 1040, 1048, 1056], anchor=1056 ===
  Action shape: (24, 80), range: [-0.4309, 0.4219], time: 0.28s
INFO:root:  --> L1 Loss vs GT action: 0.027797 (over 24/24 steps)
INFO:root:=== Chunk 44: frames [1057, 1064, 1072, 1080], anchor=1080 ===
  Action shape: (24, 80), range: [-0.5356, 0.4487], time: 0.25s
INFO:root:  --> L1 Loss vs GT action: 0.039199 (over 24/24 steps)
INFO:root:=== Chunk 45: frames [1081, 1088, 1096, 1104], anchor=1104 ===
  Action shape: (24, 80), range: [-0.5518, 0.4548], time: 0.26s
INFO:root:  --> L1 Loss vs GT action: 0.041176 (over 9/24 steps)
INFO:root:Sending reset...
INFO:root:Overall MSE : 0.000660
INFO:root:Overall L1 Loss: 0.011230
INFO:root:  hand_joints MSE: 0.001962
INFO:root:  neck MSE:        0.000714
INFO:root:  token MSE:       0.000373
INFO:root:  hand_joints L1 Loss: 0.006578
INFO:root:  neck L1 Loss:        0.019843
INFO:root:  token L1 Loss:       0.011979
INFO:root:Done.