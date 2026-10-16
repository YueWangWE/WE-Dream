# Environments

Use separate environments for H100 training and RTX 5090 deployment. The versions below reproduce the selected project environment notes; installation and GPU execution on a new machine still require verification. Run commands from the repository root.

The `.[train]` and `.[deploy]` install commands select the training and deployment dependency groups in `pyproject.toml`; `.[deploy]` includes `torchao==0.17.0`.

## H100 training

```bash
conda create -n we-dream-train python=3.11 -y
conda activate we-dream-train
# When the host lacks a compatible CUDA 12.8 build toolchain:
conda install -y -c nvidia -c conda-forge cuda-toolkit=12.8 gcc_linux-64=13 gxx_linux-64=13
python -m pip install -e '.[train]' --extra-index-url https://download.pytorch.org/whl/cu128
MAX_JOBS=8 python -m pip install --no-build-isolation flash-attn==2.8.3.post1
python -m pip install torchao==0.17.0
python -m pip check
```

The training extra pins Torch 2.8.0 and torchvision 0.23.0. torchao is included for quantization experiments on H100. Install the conda build toolchain before pip Torch to avoid a later conda solve changing it. Compile FlashAttention on a host with sufficient CPU/RAM, following your scheduler's resource policy.

## RTX 5090 / Blackwell deployment

```bash
conda create -n we-dream-deploy python=3.11 -y
conda activate we-dream-deploy
# Optional: skip if CUDA 12.8 nvcc and a compatible C++ compiler are already available.
# Otherwise install the build toolchain before the pip packages.
conda install -y -c nvidia -c conda-forge cuda-toolkit=12.8 gcc_linux-64=13 gxx_linux-64=13
python -m pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[deploy]'
# Build locally for this Torch version; do not reuse pip's wheel cache.
FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=4 NVCC_THREADS=2 \
  python -m pip install --no-build-isolation --no-cache-dir flash-attn==2.8.3.post1
python -m pip check
```

The recorded stack is Python 3.11, Torch 2.11.0+cu128, Triton 3.6.0, torchao 0.17.0 and FlashAttention 2.8.3.post1. The deploy extra does not impose the training Torch 2.8 pin.

The robot client additionally needs the SONIC control/encoder stack. Installation and service setup are tracked in the [hardware guide](HARDWARE.md#robot-services), with details to be completed by the deployment team.

## Base model files

Download the Wan2.1 model files and UMT5-XXL tokenizer using the [model download guide](CHECKPOINTS.md#base-model-files), which also lists the optional LAM and WE-Dream checkpoints.

## Installation troubleshooting

- **FlashAttention `undefined symbol` on import:** after changing Torch or reusing a compiled extension from another environment, FlashAttention may no longer match the active Torch libraries. Uninstall `flash-attn`, then rebuild the pinned version above in the affected environment using `FLASH_ATTENTION_FORCE_BUILD=TRUE`, `--no-build-isolation`, and `--no-cache-dir`.

For server startup, the Blackwell Triton patch, compilation and inference memory issues, see [deployment troubleshooting](DEPLOYMENT.md#server-startup-and-troubleshooting). Training resource and cache settings are listed in [Pretraining](PRETRAIN.md#allocation-and-environment).
