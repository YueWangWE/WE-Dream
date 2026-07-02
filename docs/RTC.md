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

## 3. KV cache 策略 —— "方案 C"（stride-2 commit，绝不改模型内部）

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

## 4. 代码位置

| 文件 | 改动 |
|---|---|
| `groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py` | 新增 `lazy_joint_video_action_rtc`（外加 `_create_soft_mask`、`_rtc_build_target`、`_rtc_*` 状态）。正常路径未动。 |
| `groot/vla/model/dreamzero/base_vla.py` | 新增 `lazy_joint_video_action_rtc` 路由。 |
| `groot/vla/model/n1_5/sim_policy.py` | 新增 `lazy_joint_forward_rtc`（归一化 obs → RTC head → 反归一化 action）。 |
| `scripts/serve/g1_sonic_server_rtc.py` | 复制自 `g1_sonic_server.py`；提取 RTC 的 obs flag，`rtc=True` 时路由到 `lazy_joint_forward_rtc`。非 RTC 时回退到 causal 路径。 |
| `scripts/serve/g1_sonic_test_client_rtc.py` | openloop RTC client：12-action 步进，偶数步 commit，step0 发 1 张图、之后每步 2 张，报告 L1 vs GT（full-chunk + executed s=12）。 |
| `scripts/serve/run_g1_sonic_server_rtc_fp8.sh` | 启动 RTC fp8 server。 |
| `scripts/serve/run_g1_sonic_test_client_rtc.sh` | 启动 RTC openloop client。 |

client 发送的 RTC obs key：`rtc`、`rtc_commit`、`inference_delay`、`execution_horizon`、
`mask_schedule`、`guidance_weight`（都在调用模型前由 server 端 pop 掉）。

---

## 5. 如何运行（openloop）

Server（FP8，flag 和正常启动一致）。openloop 时 client 在同机，用 `BIND_HOST=127.0.0.1`
只绑本地回环，避免公网端口扫描器往 websocket 端口刷被拒握手日志（默认 `0.0.0.0` 是给真机远程 client 用的）：

```bash
BIND_HOST=127.0.0.1 FP8_T5=1 FP8_EMB=1 FP8_KV=1 bash scripts/serve/run_g1_sonic_server_rtc_fp8.sh
```

Client（openloop，`s = smin = 12`，`d = dinit ≈ 10`）：

```bash
bash scripts/serve/run_g1_sonic_test_client_rtc.sh
# 或者直接：
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/serve/g1_sonic_test_client_rtc.py \
    --host localhost --port 5000 \
    --video-dir ./data/g1_sonic_lerobot_throw_trash/videos/chunk-000/observation.images.head \
    --video-name episode_000000.mp4 --num-chunks 200 \
    --prompt "pick the white toy and turn left and walk and throw it into the trash can" \
    --include-neck --action-only --execution-horizon 12 --inference-delay 10
```

`d`（dinit）对 openloop 的动力学**没有影响** —— 它只决定 RTC mask 里冻结前缀的长度。真机上再
调它（以及 `guidance_weight`）。

---

## 5b. 可视化 guidance 效果（确认 ΠGDM 近似是否 work）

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

## 5c. 推理加速：DiT 去噪步数 与 RTC warmup

### DiT 步数（`NUM_DIT_STEPS`）

调度器固定跑 `num_inference_steps = 16` 步，但 DiT 只在 `dit_step_mask` 为 True 的 index 上**真正重算 velocity**，其余步复用上一次的 velocity（仍然做 `scheduler.step`）。真正的 DiT 计算次数由环境变量 `NUM_DIT_STEPS` 控制（在**模型初始化时读一次，改它必须重启 server**）：

| `NUM_DIT_STEPS` | DiT 计算步 | mask（16 位）|
|---|---|---|
| 4 | 4 | idx 0,1,7,12 |
| 5 / 6 / 7 / 8（默认） | 5/6/7/8 | 见 `wan_flow_matching_action_tf.py` |
| 其它 | 16（全跑）| 全 True |

**开环实测（throw_trash episode_000000，H=24 d=10 s=12）：4 步 ≈ 8 步，但快 ~35%。**

| 配置 | full-chunk L1 | executed COMMIT-only L1 | commit 耗时 | non-commit 耗时 |
|---|---|---|---|---|
| 8-step gw0 | 0.01386 | 0.01070 | ~0.24s | ~0.18s |
| 4-step gw0 | 0.01355 | 0.01032 | ~0.16s | ~0.11s |
| 8-step gw5 | 0.01437 | 0.01565 | ~0.24s | ~0.18s |
| 4-step gw5 | 0.01402 | 0.01581 | ~0.16s | ~0.11s |

`COMMIT-only`（纯模型精度）8→4 步在噪声内无差别，guidance 指标（jerk / continuity）4 步还略紧。**建议 `NUM_DIT_STEPS=4`**，但锁定前最好多几条 episode / 真机复核。用法：

```bash
NUM_DIT_STEPS=4 BIND_HOST=127.0.0.1 FP8_T5=1 FP8_EMB=1 FP8_KV=1 bash scripts/serve/run_g1_sonic_server_rtc_fp8.sh
```

### commit / non-commit 耗时一大一小（正常）

commit 步比 non-commit 步多做：① VAE 编码观测帧、② 一次 re-cache 前向（写 KV）。non-commit 步两者全跳过，只跑 action 去噪循环，所以恒定快 ~0.05s。这是方案 C 的预期行为。

### RTC 专属 warmup

`warmup_compile`（普通路径）**从不调用 `lazy_joint_video_action_rtc`**，导致 RTC 路径独有的执行配置在头几步才现场编译/录制 cudagraph（表现为首次 1~2s 尖峰）。因此新增 `warmup_compile_rtc`，在 server 启动时（`g1_sonic_server_rtc.py`）跑一整个 `current_start_frame` 周期，覆盖：init（单帧，cf=0）、commit（VAE 观测编码 + re-cache）、non-commit（复用 KV、在已写 block 上生成）、满窗口 non-commit（cf=9）、kv_wrap 重置、wrap 后重填。帧数 1/4、`block_start ∈ {1,3,5,7}`（commit+non-commit 各一遍）全部走到，与真实 serving 的 shape 完全一致。实测启用后首步即满速、无尖峰。

---

## 6. 待确认 / TODO

已验证（openloop, throw_trash episode_000000）：
* **GDM guidance 有效**：gw=5 把 frozen continuity 从 0.0133 → 0.0015（≈9×），chunk-switch
  jerk 从 0.0126 → 0.0030（≈4×），且不明显损失 GT 精度。
* **KV cache 方案 C 正确**：`executed COMMIT-only` L1 ≈ 非 RTC 基线（0.0107 vs 0.0112），
  commit 步机制与原路径字节级一致。
* **non-commit 的"原地重复"风险**：gw=0 时 jerk≈信号幅度（续接很糙，ratio 0.9），gw>0 用
  guidance 显式钉在 C 的续接上（ratio 0.12），从根本上避免 —— 真机必须 gw>0。
* **DiT 4 步 ≈ 8 步**、提速 ~35%（见 §5c）。

仍待做：
* 多 episode / 真机复核 `NUM_DIT_STEPS=4`、sweep `guidance_weight` 与 `mask_schedule`。
* 奇数步的 1 帧 KV 滞后、窗口回绕附近的 guidance 节奏都是近似 —— 若真机表现差再复查。
* 真机异步系统（控制循环在 **client** 端，和 Psi0 的 server 端控频不同）—— 尚未实现。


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