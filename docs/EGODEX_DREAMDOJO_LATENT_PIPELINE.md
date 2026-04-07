# EgoDex 5Hz + DreamDojo 官方 LAM Latent 提取流程

本文档用于把 `ml-egodex` 数据处理成可用于后续预训练的数据清单，并用 **DreamDojo 官方 LAM 权重**提取 `latent_action` 标签。

> 目标：不重新训练 LAM，只下载官方 checkpoint 并做离线提取。

---

## 1. 你将得到什么

按本文档执行后，最终会得到：

- EgoDex 结构索引：
  - `data/egodex/index/egodex_index.json`
  - `data/egodex/index/egodex_index.jsonl`
- 5Hz 帧清单：
  - `data/egodex/manifests/egodex_5hz_frames.parquet`
  - `data/egodex/manifests/egodex_5hz_frames.jsonl`
- DreamDojo LAM latent：
  - `data/egodex/manifests/dreamdojo_latent_actions.parquet`
  - `data/egodex/manifests/dreamdojo_latent_actions.npz`
- 融合后清单（索引 + latent）：
  - `data/egodex/manifests/egodex_5hz_with_latent.parquet`

---

## 2. 需要下载的数据与模型

## 2.1 EgoDex 数据（官方）

参考 `ml-egodex/README.md` 的下载链接。常用入口：

- Test（小，适合先跑通）：  
  [https://ml-site.cdn-apple.com/datasets/egodex/test.zip](https://ml-site.cdn-apple.com/datasets/egodex/test.zip)
- Train Part1~Part5（大规模训练用）：
  - [part1.zip](https://ml-site.cdn-apple.com/datasets/egodex/part1.zip)
  - [part2.zip](https://ml-site.cdn-apple.com/datasets/egodex/part2.zip)
  - [part3.zip](https://ml-site.cdn-apple.com/datasets/egodex/part3.zip)
  - [part4.zip](https://ml-site.cdn-apple.com/datasets/egodex/part4.zip)
  - [part5.zip](https://ml-site.cdn-apple.com/datasets/egodex/part5.zip)

下载后解压到一个根目录（示例）：

```text
/data/egodex_raw/
  test/...
  part1/...
  part2/...
```

要求保留官方结构：`<split_or_part>/<task>/<id>.hdf5 + <id>.mp4` 配对。

## 2.2 DreamDojo 官方 LAM 权重（不训练）

- DreamDojo 模型页：  
  [https://huggingface.co/nvidia/DreamDojo](https://huggingface.co/nvidia/DreamDojo)
- 仓库文档说明（LAM）：`DreamDojo/docs/LAM.md`

请下载官方 LAM checkpoint（例如 `LAM_400k.ckpt`）到本地，例如：

```text
/home/liangh/DreamZero-private/DreamDojo/checkpoints/DreamDojo/LAM_400k.ckpt
```

---

## 3. 环境要求

建议使用你现有的 `dreamzero` 环境运行本流程，至少要有：

- `python`
- `numpy`
- `pandas`
- `pyarrow`
- `opencv-python`
- `h5py`
- `torch`
- `tqdm`

> 注意：脚本 `extract_dreamdojo_latent_actions.py` 会从 `DreamDojo/external/lam` 导入模型代码，并加载 `.ckpt`。

---

## 4. 脚本总览

本流程使用以下脚本（已在仓库）：

- `scripts/data/index_egodex_dataset.py`
- `scripts/data/build_egodex_5hz_manifest.py`
- `scripts/data/extract_dreamdojo_latent_actions.py`
- `scripts/data/join_latent_actions_to_manifest.py`

---

## 5. 端到端步骤（可直接执行）

以下命令默认在仓库根目录执行：`/home/liangh/DreamZero-private`。

### Step 1: 扫描 EgoDex 结构并生成索引

```bash
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/data/index_egodex_dataset.py \
  --egodex_root /data/egodex_raw \
  --output_json data/egodex/index/egodex_index.json \
  --output_jsonl data/egodex/index/egodex_index.jsonl
```

说明：

- 这一步只读元信息，不解码完整视频。
- 会记录每个 episode 的 `num_frames`、语言 attrs、hdf5/mp4 配对状态。

### Step 2: 生成 5Hz 清单（30Hz -> 5Hz）

```bash
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/data/build_egodex_5hz_manifest.py \
  --index_json data/egodex/index/egodex_index.json \
  --source_fps 30 \
  --target_fps 5 \
  --output_jsonl data/egodex/manifests/egodex_5hz_frames.jsonl \
  --output_parquet data/egodex/manifests/egodex_5hz_frames.parquet \
  --output_episode_json data/egodex/manifests/egodex_episodes.json
```

可选：只先跑 test split 调试

```bash
--split_allowlist test
```

### Step 3: 用 DreamDojo 官方 LAM 提取 latent action

```bash
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/data/extract_dreamdojo_latent_actions.py \
  --manifest data/egodex/manifests/egodex_5hz_frames.parquet \
  --dreamdojo_root ./DreamDojo \
  --lam_ckpt ./DreamDojo/checkpoints/DreamDojo/LAM_400k.ckpt \
  --device cuda:0 \
  --batch_size 64 \
  --output_parquet data/egodex/manifests/dreamdojo_latent_actions.parquet \
  --output_npz data/egodex/manifests/dreamdojo_latent_actions.npz \
  --save_jsonl data/egodex/manifests/dreamdojo_latent_actions.jsonl
```

说明：

- 该脚本按 `(episode_uid, src_frame_idx)` 读取两帧 `(t, t+stride)`，送入 LAM。
- 结果存为 `latent_action` 向量，默认维度来自 checkpoint（常见 32）。
- `--boundary_mode` 默认 `drop`，会丢掉没有下一帧的尾部采样点；可改 `repeat_last`。

### Step 4: 将 latent action 回填到 5Hz 清单

```bash
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/data/join_latent_actions_to_manifest.py \
  --manifest data/egodex/manifests/egodex_5hz_frames.parquet \
  --latent_file data/egodex/manifests/dreamdojo_latent_actions.parquet \
  --output_parquet data/egodex/manifests/egodex_5hz_with_latent.parquet \
  --output_missing_jsonl data/egodex/manifests/egodex_5hz_missing_latent.jsonl
```

---

## 6. 快速校验

建议做三条检查：

- 样本数是否一致（或仅少量边界丢失）：
  - `manifest_rows` vs `extracted_rows`
- `missing_latent_rows` 是否在预期范围（通常为每个 episode 尾部极少量）
- `latent_action` 维度是否稳定一致（例如都为 32）

可先用小规模 debug：

```bash
/home/liangh/miniconda3/envs/dreamzero/bin/python \
scripts/data/extract_dreamdojo_latent_actions.py \
  --manifest data/egodex/manifests/egodex_5hz_frames.parquet \
  --dreamdojo_root ./DreamDojo \
  --lam_ckpt ./DreamDojo/checkpoints/DreamDojo/LAM_400k.ckpt \
  --device cuda:0 \
  --max_rows 2000
```

---

## 7. 常见问题

### Q1: 会不会很占空间？

- 这些产物主要是索引和向量标签，不是原始视频本体。
- 最大通常是 `*_with_latent.parquet`，但总体仍远小于原始 mp4/hdf5。

### Q2: 为什么有 missing latent 行？

- 多数来自边界帧（`t + stride` 超界）。
- 可用 `--boundary_mode repeat_last` 减少缺失，但语义上会引入“重复末帧”的近似。

### Q3: 我不想训练 LAM，这个流程是否需要训练？

- 不需要。本文档默认直接使用官方下载的 `.ckpt` 做提取。

---

## 8. 下一步建议

拿到 `egodex_5hz_with_latent.parquet` 后，你可以：

- 继续构建 DreamZero 预训练 dataloader（输入视频/语言，监督 latent action）
- 在小子集先跑 1k step 验证 loss 和时序对齐，再扩展到全量

