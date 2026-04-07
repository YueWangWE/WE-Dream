# Latent Action Model

## 一、目录结构
external/lam_project/
├── main.py               # 训练/测试入口（一行 LightningCLI）
<!-- Historical resource-allocation detail omitted. -->
├── launch.sh             # 多节点训练脚本
├── test.sh               # 测试脚本
├── config/
│   └── lam_0.yaml        # 训练配置文件
└── lam/
    ├── model.py           # LAM LightningModule（含训练逻辑）
    ├── dataset.py         # 视频数据集
    └── modules/
        ├── lam.py         # LatentActionModel 核心网络
        ├── blocks.py      # Transformer块、patchify/unpatchify
        └── embeddings.py  # RoPE位置编码

## 二、训练
### 第一步：准备数据集

数据集只需要是包含 .mp4 视频文件的文件夹，代码会递归搜索。修改 config/lam_0.yaml 中的 dataset_paths：

```yaml
data:
  dataset_paths:
    - /your/video/dataset/folder1
    - /your/video/dataset/folder2
  num_frames: 2           # 固定为2，LAM只需要帧对
  randomize: true         # 随机抽取帧对
  batch_size: 20
  sampling_strategy: dataset  # dataset/sample/log/pi 四种采样策略
```

### 第二步：启动训练

```bash
cd external/lam_project
<!-- Historical resource-allocation detail omitted. -->
bash train.sh
# 多节点（传入config索引）
bash launch.sh 0
```
或者直接用 torchrun：
```bash
cd external/lam_project
export PYTHONPATH=$(pwd):$PYTHONPATH
torchrun \
<!-- Historical resource-allocation detail omitted. -->
    main.py fit \
    --config config/lam_0.yaml
```
训练 checkpoint 会保存在 exp_ckpts/，log 在 exp_logs/，可视化重建图片在 exp_imgs/。

训练配置关键参数：

```yaml
model:
  lam_model_dim: 1024     # Transformer维度
  lam_latent_dim: 32      # latent action维度
  lam_patch_size: 16      # patch大小（输入图像需可被16整除）
  lam_enc_blocks: 24      # 编码器层数
  lam_dec_blocks: 24      # 解码器层数
  lam_num_heads: 16       # 注意力头数
  beta: 0.000001          # KL损失权重（极小，近似deterministic）
trainer:
  precision: 16-mixed
  gradient_clip_val: 0.3
  strategy: ddp_find_unused_parameters_false
```

## 三、测试（test_step）
使用 test.sh，需要指定 checkpoint 路径：

```bash
cd external/lam_project
python main.py test \
    --ckpt_path exp_ckpts/last.ckpt \
    --config config/lam_0.yaml
```


## 四、加载预训练权重进行 Inference
### 方式一：使用项目内置的 external/lam/model.py（推荐）

这个版本的 LAM 类多了 ckpt_path 参数，支持在构造时直接加载权重：

```python
import sys
sys.path.insert(0, "/path/to/DreamDojo")
from external.lam.model import LAM
import torch
# 构造模型并加载预训练权重
model = LAM(
    image_channels=3,
    lam_model_dim=1024,
    lam_latent_dim=32,
    lam_patch_size=16,
    lam_enc_blocks=24,
    lam_dec_blocks=24,
    lam_num_heads=16,
    ckpt_path="checkpoints/DreamDojo/LAM_400k.ckpt"  # HuggingFace下载的权重
)
model.eval()
```
加载逻辑在 reload_ckpt 中：


```python
# model.py
# Lines 55-65
    def reload_ckpt(self, ckpt_path: str) -> None:
        if path.exists(ckpt_path):
            lam = torch.load(ckpt_path, map_location="cpu")["state_dict"]
            missing, unexpected = self.load_state_dict(lam, assign=True)
            print(f"Restored LAM from {ckpt_path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
            if len(missing) > 0:
                print(f"Missing LAM keys: {missing}")
            if len(unexpected) > 0:
                print(f"Unexpected LAM keys: {unexpected}")
        else:
            print(f"LAM checkpoint {ckpt_path} does not exist")
```
### 方式二：直接用 PyTorch Lightning 加载

```python
from external.lam_project.lam.model import LAM
# Lightning原生加载方式
model = LAM.load_from_checkpoint("exp_ckpts/last.ckpt")
model.eval()
```
## 五、推理提取 latent action
```python
import torch
import torch.nn.functional as F
from einops import rearrange
# 假设 model 已加载（见上）
model.eval()
# 准备输入：连续两帧视频，归一化到 [0, 1]，分辨率 240x320
# frame_t, frame_t1: numpy array (H, W, 3) 或 tensor
import cv2
import torch
def extract_latent_action(model, frame_t, frame_t1):
    """
    输入两帧 BGR 图像（numpy），返回 32 维 latent action 向量
    """
    def preprocess(frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = torch.from_numpy(frame).float() / 255.0
        # 裁剪为 4:3
        h, w = frame.shape[:2]
        target_ratio = 640 / 480
        if w / h > target_ratio:
            target_w = int(h * target_ratio)
            frame = frame[:, (w - target_w)//2 : (w - target_w)//2 + target_w]
        elif w / h < target_ratio:
            target_h = int(w / target_ratio)
            frame = frame[(h - target_h)//2 : (h - target_h)//2 + target_h]
        # resize 到 240x320
        frame = rearrange(frame, "h w c -> c h w").unsqueeze(0)
        frame = F.interpolate(frame, (240, 320), mode="bilinear")
        frame = rearrange(frame, "1 c h w -> h w c")
        return frame
    f0 = preprocess(frame_t)
    f1 = preprocess(frame_t1)
    videos = torch.stack([f0, f1], dim=0).unsqueeze(0)  # (1, 2, 240, 320, 3)
    with torch.no_grad():
        outputs = model.lam({"videos": videos})
    
    z_rep = outputs["z_rep"]  # (1, 1, 1, 32)
    return z_rep.squeeze()    # (32,)
```
encode 方法推理时直接返回 z_mu（不做采样），对应 lam.py 第 73-74 行：


```python
# lam.py
# Lines 73-74
        if not self.training:
            z_rep = z_mu
```
## 六、从 HuggingFace 下载预训练权重
官方权重在 https://huggingface.co/nvidia/DreamDojo，下载后放到：

checkpoints/DreamDojo/LAM_400k.ckpt
或者用 huggingface-cli：
```bash
huggingface-cli download nvidia/DreamDojo LAM_400k.ckpt \
    --local-dir checkpoints/DreamDojo/
```

## 七、关键注意事项
| 事项 | 说明 |
| --- | --- |
| 输入分辨率 | 必须为 240×320（模型 patch_size=16，需可被16整除） |
| 输入帧数 | 固定为 2帧（当前帧 + 下一帧） |
| 像素范围 | [0, 1] 浮点数 |
| 推理时 z_rep | 直接取 z_mu（均值），不做随机采样 |
| PYTHONPATH | 训练时需 export PYTHONPATH=external/lam_project:$PYTHONPATH |
| checkpoint格式 | Lightning格式，key为 state_dict，加载时 torch.load(ckpt)["state_dict"] |
