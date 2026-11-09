# Environments

Use separate environments for H100 training and RTX 5090 deployment. Run commands from the repository root.

> `.[train]` and `.[deploy]` select the corresponding dependencies in `pyproject.toml`.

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

> **Installation notes**
> - Training uses Torch 2.8.0 / torchvision 0.23.0; torchao supports H100 quantization experiments.
> - Install the optional conda toolchain **before** pip Torch. FlashAttention compilation needs sufficient CPU/RAM.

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

> **Deployment stack:** Python 3.11 · Torch 2.11.0+cu128 · Triton 3.6.0 · torchao 0.17.0 · FlashAttention 2.8.3.post1.

> **Robot client:** install the SONIC whole-body controller and encoder using the [SONIC robot stack guide](SONIC.md); hardware details are described in [Hardware](HARDWARE.md).

## Base model files

Download the Wan2.1 model files and UMT5-XXL tokenizer using the [model download guide](CHECKPOINTS.md#base-model-files), which also lists the optional LAM and WE-Dream checkpoints.

## Installation troubleshooting

- **FlashAttention `undefined symbol` on import:** after changing Torch or reusing a compiled extension from another environment, FlashAttention may no longer match the active Torch libraries. Uninstall `flash-attn`, then rebuild the pinned version above in the affected environment using `FLASH_ATTENTION_FORCE_BUILD=TRUE`, `--no-build-isolation`, and `--no-cache-dir`.
