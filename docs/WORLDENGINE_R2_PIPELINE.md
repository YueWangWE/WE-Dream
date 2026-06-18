# WorldEngine 全量数据处理（R2 流式拉取 → 处理 → 删除）

把 Cloudflare R2 上约 **19.26 TB** 的 WorldEngine 交付数据（`YOUR_DATA_BUCKET/batch_0605/`），
在本地放不下全量原始数据的前提下，**分片地「拉一片 → 处理一片 → 删一片」**，最终产出两个
LeRobot 数据集（hand-action 48-D 与 LAM latent），并对 Slurm 抢占、节点丢失、网络中断、
中途被 kill 等情况做到**幂等、可断点续跑、绝不留半成品**。

> 单步处理逻辑（index / export / hand / latent / convert）完全复用现有脚本，本流程只是把它们
> 串成一个抗中断的分布式驱动层。各步的数据源/定义见
> [`WORLDENGINE_HAND_ACTION_PIPELINE.md`](WORLDENGINE_HAND_ACTION_PIPELINE.md) 与
> [`WORLDENGINE_DREAMDOJO_LATENT_PIPELINE.md`](WORLDENGINE_DREAMDOJO_LATENT_PIPELINE.md)。

---

## 0. 关键前提与磁盘预算（务必先读）

实测环境：
- `/mnt/beegfs`（共享盘）42T，**仅剩 ~4.5T**（90% 已用）。
- 节点本地 `/`、`/tmp` 仅几百 G；`/dev/shm` ~1T（内存盘）。
- 全量 19.26TB mcap **永远不可能全放下**，因此必须流式处理。

输出体量估算（mcap→mp4 实测约 21%，再降到 480p 后）：
- **最终 mp4 视频库 ≈ 1.8 TB**（常驻 beegfs，两个 LeRobot 数据集都 **symlink** 到它，不重复占用）。
- hand / latent parquet 很小（合计 ~几十 GB）。
- 全量约 **46 万个 episode**（单个 uuid 目录实测 4812 段 / 0.2TB → 全量外推）。

> ⚠️ **前置动作（你来做）**：开跑前确保 beegfs 至少腾出 **≥ 6 TB**（1.8TB 视频 + parquet +
> 转换中的临时 + 同时在途的若干分片暂存 + 余量）。本流程默认所有路径都在 beegfs 上。

可选地降低体量：在 `r2_env.sh` 里把 `SCALE_WIDTH` 改 `640`（360p，≈1TB）或 `0`（保持 720p，≈4TB）。

---

## 1. 设计总览

```
┌─ 一次性：r2_make_shards.py ────────────────────────────────────────┐
│  rclone 列举整个 bucket（带大小，缓存到 shards/listing.tsv）        │
│  按 ~40GB 一片切成 shard_XXXX.lst（每片是一组 mcap 对象 key）        │
│  校验所有文件 stem 全局唯一（mp4 按 uid=stem 平铺，重名会互相覆盖）  │
└───────────────────────────────────────────────────────────────────┘
        │ 约 480 个分片
        ▼
┌─ 每个分片（worker 认领，pull→process→delete，全程幂等）────────────┐
│  CPU 阶段（r2_worker.sh --role cpu）：                              │
│    rclone copy 本片 mcap → stage/                                  │
│    index  → index/native/shard_XXXX.jsonl                         │
│    export → videos/<uid>.mp4 (480p)  +  index/mp4/shard_XXXX.jsonl │
│    hand   → hand/shard_XXXX/shard_0000.parquet                    │
│    删除 stage/ 原始 mcap  →  写 state/shard_XXXX.cpu.done          │
│  GPU 阶段（r2_worker.sh --role gpu，需 cpu.done 才能开始）：        │
│    LAM latent（读 mp4）→ latent/shard_XXXX.parquet                 │
│    写 state/shard_XXXX.gpu.done                                    │
└───────────────────────────────────────────────────────────────────┘
        │ 所有分片完成后
        ▼
┌─ 一次性：r2_finalize.sh（Stage B，全量数据上做）───────────────────┐
│  合并 index/mp4/*.jsonl → mp4_all.jsonl                            │
│  合并 hand / latent parquet                                        │
│  convert → lerobot_hand/    （video_mode=symlink → videos/）       │
│  convert → lerobot_latent/  （同一份 videos/，不重复占盘）         │
└───────────────────────────────────────────────────────────────────┘
```

**CPU 与 GPU 同时跑**：每个节点同时拉起 `CPU_LOOPS` 个 CPU worker（下载/导出/抽手部，吃 CPU+网络）
<!-- Historical resource-allocation detail omitted. -->
的分片，天然流水线并行——正好一个几乎不用 GPU、一个只用 GPU。

> 为什么 **删 mcap 只能发生在转 LeRobot 之前**：你说得对。hand 直接读 mcap、latent 读 mp4，
> 二者在分片级处理完后 mcap 即可删除。但 `convert`（step 4）要给出**全局**的 episode_index /
> task_index / info.json / stats，必须在所有分片产物齐了之后一次性做——此时 mcap 早已删光，
> `convert` 只需要 mp4（常驻）+ parquet，不再碰 mcap。

---

## 2. 抗中断 / 断点续跑保证

所有协调状态都在 beegfs 的 `state/` 下，跨节点可见、重启可读：

<!-- Historical resource-allocation table omitted. -->

**幂等性是底线**：即使两个 worker 偶发同时处理同一分片，每一步都是「跳过已存在 / 覆盖为相同内容」，
结果一致；删 mcap + 标 done 是最后一步，窗口极小。

---

## 3. 运行步骤

### 3.0 一次性准备
```bash
cd /mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private
# 确认 beegfs 已腾出 ≥6TB；R2 凭据在 docs/r2.txt（脚本自动读取）
```

### 3.1（可选）先生成分片计划
提交脚本会在没有分片计划时自动生成；也可手动先跑（列举一次约几分钟，结果缓存）：
```bash
source scripts/data/r2_env.sh
python scripts/data/r2_make_shards.py
cat $ROOT/shards/manifest.json      # 看总量 / 分片数 / 每片大小
```

<!-- Historical resource-allocation detail omitted. -->
```bash
CPU_LOOPS=8 RCLONE_TRANSFERS=32 sbatch scripts/data/submit_r2_pipeline.sh
```
> ⚠️ **实跑用的就是上面这条**（带 `CPU_LOOPS=8 RCLONE_TRANSFERS=32`），不是裸 `sbatch`。
> 这两个值高于 `r2_env.sh` 的默认（`4` / `16`）：R2 外网出口单流只有 ~1.5 MB/s，靠堆并发才能拉起来，
<!-- Historical resource-allocation detail omitted. -->
> 否则会退回默认的低并发。`EXPORT_WORKERS` 会按 `nproc/CPU_LOOPS` 自动分摊，不会超订 CPU。

变体：
```bash
<!-- Historical resource-allocation detail omitted. -->
ROLE=cpu CPU_LOOPS=8 RCLONE_TRANSFERS=32 sbatch scripts/data/submit_r2_pipeline.sh    # 某些节点只做 CPU 阶段
ROLE=gpu sbatch scripts/data/submit_r2_pipeline.sh                                    # 另一些节点只做 latent
```
<!-- Historical resource-allocation detail omitted. -->
> CPU_LOOPS/RCLONE_TRANSFERS/…）才是 env。被抢占/到点后，**再用同一条命令 `sbatch` 即可续跑**，
> 已完成分片自动跳过。
>
> 注意：worker 从启动到首次 `rclone copy` 有 **~3–5 分钟**启动延迟（建连 + sanity 检查，慢网络下更明显），
> 期间 `state/` 无锁、`stage/` 为空属正常，不是卡住。

### 3.3 监控进度
```bash
ROOT=/mnt/beegfs/datasets/gt_wam_data/worldengine_r2
echo "cpu_done=$(ls $ROOT/state/*.cpu.done 2>/dev/null | wc -l) \
gpu_done=$(ls $ROOT/state/*.gpu.done 2>/dev/null | wc -l) \
total=$(ls $ROOT/shards/shard_*.lst | wc -l)"
ls $ROOT/state/*.fail 2>/dev/null                # 看是否有反复失败的分片
tail -f $ROOT/logs/cpu_shard_0000.log            # 单分片详细日志
du -sh $ROOT/videos $ROOT/stage                  # 视频库 / 在途暂存占用
```

### 3.4 全部分片完成后，转 LeRobot + GEAR（Stage B）
```bash
source scripts/data/r2_env.sh
bash scripts/data/r2_finalize.sh                 # 未全部完成会拒绝；加 --force 可处理部分
```
`r2_finalize.sh` 依次做：合并 index/parquet → `convert_30hz_manifest_to_lerobot.py`（转两个
LeRobot，symlink 视频）→ `convert_lerobot_to_gear.py`（在每个 LeRobot 上**原地**生成 GEAR 元数据，
训练直接消费）。产物：
- `$ROOT/lerobot_hand/`   ← hand-action 48-D（LeRobot + GEAR，tag `hand_pretrain_worldengine`）
- `$ROOT/lerobot_latent/` ← LAM latent（LeRobot + GEAR，tag `dream_pretrain_worldengine`）
- `$ROOT/videos/`         ← 共享 mp4 库（两个数据集都 symlink 到这里，**不要删**）

---

## 4. 可调参数（在 `scripts/data/r2_env.sh` 顶部或 `export` 覆盖）

<!-- Historical resource-allocation table omitted. -->

> **「实跑用值」与默认不同的两项（`CPU_LOOPS=8`、`RCLONE_TRANSFERS=32`）**：未写进 `r2_env.sh` 默认，
> 而是在 `sbatch` 命令前 `export`（见 §3.2）。原因是它们与具体集群的外网带宽强相关，留作可调；
> 当前 R2 出口下用 8/32 实测最优（~74 MB/s vs 默认 4/16 的 ~58 MB/s）。

调优提示：CPU/GPU 谁是瓶颈看 `videos/` 增长 vs `gpu.done` 增长——若 mp4 积压则 GPU 慢，
可增加 GPU 节点占比；若 GPU 饿着则 CPU/网络慢，可继续增大 `CPU_LOOPS` / `RCLONE_TRANSFERS`
（收益递减，且过高可能被 R2 限流）。

---

## 5. 产出文件布局

```
$ROOT/
├── shards/        shard_XXXX.lst（对象 key 列表）, listing.tsv, manifest.json
├── state/         shard_XXXX.{cpu,gpu}.done / .lock/ / .fail   ← 进度与锁
├── stage/         shard_XXXX/ 原始 mcap（处理完即删，平时几乎为空）
├── videos/        <uid>.mp4   ← 永久 480p 视频库（~1.8TB）
├── index/
│   ├── native/    shard_XXXX.jsonl（含 mcap_path，hand 用）
│   ├── mp4/       shard_XXXX.jsonl（含 mp4_path，latent/convert 用）
│   └── mp4_all.jsonl（finalize 合并）
├── hand/          shard_XXXX/shard_0000.parquet   →  hand_all.parquet
├── latent/        shard_XXXX.parquet              →  latent_all.parquet
├── lerobot_hand/    最终数据集（symlink videos/）
├── lerobot_latent/  最终数据集（symlink videos/）
└── logs/          每分片每阶段日志
```

---

## 6. 故障排查

- **`rclone not found` / 缺凭据**：`r2_env.sh` 的 `r2_sanity` 会报错；确认 `RCLONE` 路径与
  `docs/r2.txt` 内容。
- **`make_shards` 报「duplicate episode stems」**：说明有两个 mcap 文件名相同，平铺 mp4 会互相
  覆盖。需要让 uid 唯一（在 `worldengine_mcap_utils.stable_episode_uid` 里把 uuid 目录并入），
  再 `--refresh` 重切。当前交付数据实测无重名。
- **某分片一直 `.fail`**：看 `logs/cpu_shard_XXXX.log` / `gpu_shard_XXXX.log`；删除对应
  `state/shard_XXXX.{role}.fail` 可让其重试。
- **beegfs 写满**：暂停作业，清理或降 `SCALE_WIDTH`；`stage/` 在途数据可安全删（未 done 的分片会重下）。
- **想重跑某分片**：删 `state/shard_XXXX.*` 对应 done/lock/fail 标记即可（产物会被 `--resume` 复用，
  不会重复劳动）。
```
