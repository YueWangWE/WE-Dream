# G1 deployment

Default: **one RTX 5090, RTC + quantization, neck enabled, stride1 KV scheme**. Use the [deployment environment](ENVIRONMENT.md) and one of the [G1 finetuned checkpoints](CHECKPOINTS.md#g1-finetuned-models), with 45-D state / 80-D action. All commands run from the repository root; server and client run in separate terminals. Real-robot execution also requires the [hardware and robot services](HARDWARE.md). The examples below use `checkpoints/we-dream-g1-latent-2kh-data` from the download guide; substitute another checkpoint directory as needed.

## 1. RTC + quantization (default)

```bash
conda activate we-dream-deploy
MODEL_PATH=checkpoints/we-dream-g1-latent-2kh-data \
  bash scripts/serve/serve.sh rtc-fp8
```

The server preset expands to:

```bash
ulimit -s 1048576
export TORCHINDUCTOR_CACHE_DIR=cache/inductor/rtc-fp8-step4
CUDA_VISIBLE_DEVICES=0 NUM_DIT_STEPS=4 RTC_STRIDE1=1 PYTHONPATH=. \
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/serve/g1_sonic_server_rtc.py \
  --host 127.0.0.1 --port 5000 --include-neck \
  --model-path checkpoints/we-dream-g1-latent-2kh-data \
  --warmup-mode action_only \
  --fp8 --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding --fp8-kv-cache
```

Client:

```bash
PYTHONPATH=. python scripts/serve/g1_sonic_client_rtc.py \
  --policy-host 127.0.0.1 --policy-port 5000 --include-neck \
  --prompt "pick the white toy and turn left and walk and throw it into the trash can" \
  --execution-horizon 12 --inference-delay 10 --guidance-weight 5.0 --kv-scheme stride1
```

RTC always sends `action_only_inference=True`. **No `--action-only` flag is required or accepted by this RTC client.** `--kv-scheme stride1` must match server `RTC_STRIDE1=1`.

## 2. Quantization without RTC

```bash
MODEL_PATH=checkpoints/we-dream-g1-latent-2kh-data bash scripts/serve/serve.sh fp8
```

This starts `g1_sonic_server.py` with the same four quantization flags, `NUM_DIT_STEPS=8`, `RTC_STRIDE1=0`, neck enabled and action-only warmup. Use the ordinary client:

```bash
PYTHONPATH=. python scripts/serve/g1_sonic_client.py \
  --policy-host 127.0.0.1 --policy-port 5000 --include-neck --action-only \
  --prompt "pour water"
```

## 3. BF16 without RTC

Use a sufficiently large GPU such as an H100 80 GB; **the BF16 model does not fit a 32 GB RTX 5090**.

```bash
MODEL_PATH=checkpoints/we-dream-g1-latent-2kh-data bash scripts/serve/serve.sh bf16
PYTHONPATH=. python scripts/serve/g1_sonic_client.py \
  --policy-host 127.0.0.1 --policy-port 5000 --include-neck --action-only \
  --prompt "pour water"
```

This uses the ordinary server, no quantization flags, `NUM_DIT_STEPS=8` and `--warmup-mode both`. For joint video/action inference, omit `--action-only` on the ordinary client and warm up `both` or `normal` on a server with adequate memory. The default 5090 recipe targets action-only inference; do not assume joint inference fits under the same allocation.

Preview any server preset without loading the model:

```bash
DRY_RUN=1 bash scripts/serve/serve.sh rtc-fp8
DRY_RUN=1 bash scripts/serve/serve.sh fp8
DRY_RUN=1 bash scripts/serve/serve.sh bf16
```

## Parameter reference

| Server setting | Effect |
|---|---|
| `MODEL_PATH` / `--model-path` | Checkpoint with safetensors, config and experiment metadata |
| `POLICY_HOST` / `--host`, `POLICY_PORT` / `--port` | Bind address/port; default loopback:5000. Set an appropriate interface for a remote client |
| `CUDA_VISIBLE_DEVICES` | GPU selection; presets use one GPU |
| `NUM_DIT_STEPS` | DiT evaluation schedule; RTC defaults to 4, ordinary presets to 8; solver still has 16 updates |
| `--include-neck` | Final 45-D/80-D interface; enabled by default |
| `WARMUP_MODE` / `--warmup-mode` | Compile `action_only`, `normal` or `both`; does not override request mode |
| Four FP8 flags | Independent DiT, text-linear, embedding and self-KV controls; see [Model](MODEL.md) |
| `--save-dumps` | Extra video decoding and artifact writes; off by default; affects timing/memory |
| `--enable-dit-cache` | Accepted legacy flag, no active model reader; not needed in the released commands |

| Client setting | Effect |
|---|---|
| `--policy-host`, `--policy-port` | Policy server endpoint |
| `--prompt` | Task instruction |
| `--include-neck` | Final neck interface; enabled by default |
| `--action-only` (ordinary client only) | Skip future video denoising; omit for joint inference |
| `--execution-horizon 12` (RTC) | Replan cadence in executed actions, within a 24-action prediction |
| `--inference-delay 10` (RTC) | Guided-prefix delay in action ticks |
| `--guidance-weight 5.0` (RTC) | Prefix guidance strength |
| `--mask-schedule exponential` (RTC) | Guidance mask schedule |
| `--kv-scheme stride1` (RTC) | Match the server's stride1 cache behavior |
| `--camera-host/port` | Camera service endpoint; generic local defaults, replace for your robot |
| `--wbc-host/port/topic` | Measured body/hand state subscription |
| `--zmq-host/port/topic` | SONIC/WBC action publication |
| `--neck-pub-host/port`, `--neck-state-zmq` | Neck command publisher and measured-state subscriber |

Use each client's `--help` for ancillary logging/stabilization options. The client rounds/clips the **SONIC token slice only** to steps of 0.0625 in [-0.625,0.625]; hand/neck channels retain their own interpretation. This control-token quantization is separate from model FP8 quantization.

## Open-loop client (no robot)

Start the **ordinary** server (`fp8` or `bf16` preset), then:

```bash
PYTHONPATH=. python scripts/serve/g1_sonic_test_client.py \
  --host 127.0.0.1 --port 5000 \
  --video-dir data/g1_sonic_lerobot_we-dream-release/videos/chunk-000/observation.images.head \
  --video-name episode_000000.mp4 --num-chunks 200 \
  --prompt "pour water" --action-only --include-neck
```

The matching parquet must be present in the same dataset layout. The client reports overall, hand, neck and token MSE against ground truth. Check data/checkpoint dimensions and task text first. This validates policy replay, not hardware execution. `g1_sonic_test_client_rtc.py` is also retained for RTC-specific replay; use its `--help` with the RTC server.

## Server startup and troubleshooting

The `rtc-fp8` preset includes the 5090 startup settings:

| Setting | Purpose |
| --- | --- |
| `ulimit -s 1048576` | Raise the process stack limit to 1 GiB for the recorded deep-recursion failure during Inductor cold compilation; this is not GPU memory allocation |
| `TORCHINDUCTOR_CACHE_DIR=cache/inductor/rtc-fp8-step4` | Keep compiled artifacts for reuse across starts |
| `NUM_DIT_STEPS=4` | Select the four-evaluation DiT schedule |
| `RTC_STRIDE1=1` | Enable the server side of the client's `--kv-scheme stride1` |
| Quantization flags and `--warmup-mode action_only` | Load the quantized model and warm up the default inference mode |

For the recorded Blackwell environment, the model module applies `_patch_triton_sm120()` **at import, before model compilation**. It changes Triton's architecture string for capability 120 from `sm_120a` to `sm_120`. It is an in-process compatibility patch: it does not edit `site-packages`, and it skips patching when the installed function already returns `sm_120`.

If diagnosing a compilation failure, check the same process before and after importing the model module. This imports code without loading checkpoint weights:

```bash
python - <<'PY'
# Preserve the training entrypoint's import order if DeepSpeed is installed.
import importlib.util
if importlib.util.find_spec("deepspeed") is not None:
    import deepspeed
from triton.backends.nvidia import compiler as tc
print("before model import:", tc.sm_arch_from_capability(120))
import groot.vla.model.we_dream.action_head.wan_flow_matching_action_tf
print("after model import:", tc.sm_arch_from_capability(120))
assert tc.sm_arch_from_capability(120) == "sm_120"
PY
```

An `sm_120a` result **before** the model import does not mean the project patch failed. Editing Triton's installed source makes an environment-wide change and is not required for the normal server launch above.

- **5090 compilation segfault:** use the launcher so the stack limit is set, and check the import-time patch above. Upgrading Torch alone did not resolve the recorded failure. Leave repeated timed `faulthandler` stack dumps disabled during deep cold compilation.
- **Cold start appears stuck:** VAE/DiT compilation can take substantial time. Reuse the compile cache for subsequent starts; select a fresh cache directory after changing Torch/Triton or graph settings.
- **CUDA OOM on 5090:** use the complete action-only quantized preset. Loading must quantize blockwise; loading the full BF16 model first does not fit. Joint inference and diagnostic video dumps require additional memory.
- **Extension import failures:** follow the [environment installation troubleshooting](ENVIRONMENT.md#installation-troubleshooting).

## Robot services — deployment-team TODO

Hardware configuration, external services and robot bring-up instructions are maintained in [Hardware](HARDWARE.md). The deployment team must complete the marked sections there, including the camera preprocessing check.
