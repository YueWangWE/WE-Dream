# Inference and deployment

WE-Dream predicts hand joints, neck angles and a 64-D SONIC motion token. The SONIC whole-body controller decodes the token into whole-body joint targets on the G1.

The released post-trained model uses **SONIC 1.0**: the `policy/release` controller and its `v1` encoder. The default is one RTX 5090 with RTC + FP8, neck control and stride1 enabled, and a 45-D state / 80-D action interface.

See [hardware configuration](HARDWARE.md) for hardware requirements.

## 0. Components

Initialize the pinned SONIC submodule from the WE-Dream repository root:

```bash
git submodule update --init --recursive third_party/GR00T-WholeBodyControl
git -C third_party/GR00T-WholeBodyControl lfs pull
```

Follow the guides in the table below to install dependencies and download models; no separate SONIC clone is needed. Run the linked SONIC installation commands from `third_party/GR00T-WholeBodyControl`. Start the commands below from the WE-Dream repository root.

| Component | Runs on | Program | Environment | Setup |
|---|---|---|---|---|
| Camera and neck service | G1 onboard computer | `zed_server.py` (SONIC repo) | `zed` conda env on the G1 | [G1 camera and neck installation](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/ae8d56c709ee17318583d0005945101bb482fd1a/docs/source/getting_started/installation_g1_camera_neck.md) |
| Whole-body controller | Control computer | `gear_sonic_deploy/deploy.sh` (SONIC repo) | `gear_sonic_deploy/scripts/setup_env.sh` | [Deploy installation](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/ae8d56c709ee17318583d0005945101bb482fd1a/docs/source/getting_started/installation_deploy.md) and [model download](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/ae8d56c709ee17318583d0005945101bb482fd1a/docs/source/getting_started/download_models.md) |
| Policy server | GPU host (RTX 5090 32 GB) | `scripts/serve/serve.sh` | `we-dream-deploy` | [Installation](../README.md#installation) |
| Robot client | Control computer | `scripts/serve/g1_sonic_client_rtc.py` or `g1_sonic_client.py` | `we-dream-deploy` | Same as the policy server |

The GPU host and control computer can be the same machine.

Connect the control computer to the G1 over wired Ethernet, using `192.168.123.222` for the control computer and `192.168.123.164` for the G1.

> **Separate hosts:** set server `POLICY_HOST` to a bind address reachable by the client, and client `--policy-host` to the GPU host's address.

## 1. G1 onboard: camera and neck

Copy `third_party/GR00T-WholeBodyControl/gear_sonic/scripts/zed_server.py` to the G1 and run it in the `zed` environment:

```bash
sudo chmod 777 /dev/ttyUSB0
conda activate zed
python zed_server.py --enable-neck-motor --pose-zmq tcp://192.168.123.222:5570
```

## 2. Control computer: whole-body controller

```bash
cd third_party/GR00T-WholeBodyControl/gear_sonic_deploy
source scripts/setup_env.sh
./deploy.sh --input-type zmq real
```

## 3. RTC inference

Open separate server and client terminals in the WE-Dream repository directory. The example runs both on the same machine; use the network settings above when running on separate hosts.

**Server (GPU host)**

```bash
conda activate we-dream-deploy
MODEL_PATH=checkpoints/we-dream-g1-latent-10kh \
  bash scripts/serve/serve.sh rtc-fp8
```

**Client (control computer)**

```bash
conda activate we-dream-deploy
# Wait for the policy server and SONIC controller to be ready.
export SONIC_ENCODER_MODEL=third_party/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_encoder.onnx
export SONIC_ENCODER_VERSION=v1
PYTHONPATH=. python scripts/serve/g1_sonic_client_rtc.py \
  --policy-host 127.0.0.1 --policy-port 5000 --include-neck \
  --camera-host 192.168.123.164 --camera-port 5558 \
  --neck-state-zmq tcp://192.168.123.164:5560 \
  --prompt "pick up the banana and place it into the wooden box" \
  --execution-horizon 12 --inference-delay 10 --guidance-weight 5.0 --kv-scheme stride1
```

> RTC always predicts actions only and does not accept `--action-only`; client `--kv-scheme stride1` must match server `RTC_STRIDE1=1`.

## 4. Start and stop sequence

1. **G1**: start `zed_server.py`.
2. GPU host: start the policy server and wait for port 5000.
3. Control computer: start `deploy.sh` and press `y` at its confirmation prompt.
4. Control computer: start the client.
5. In the deploy terminal press `]`; the robot stands. Then press `Enter`; the robot follows the policy.

To stop: press `Enter` in the deploy terminal, stop the client with `Ctrl-C`, press `o` in the deploy terminal, then stop `zed_server.py`.

## 5. Non-RTC inference

Use the camera, neck service and whole-body controller above. Choose FP8 or BF16 for the policy server; both use the same ordinary client.

**Server (GPU host)**

FP8:

```bash
conda activate we-dream-deploy
MODEL_PATH=checkpoints/we-dream-g1-latent-10kh \
  bash scripts/serve/serve.sh fp8
```

BF16:

```bash
conda activate we-dream-deploy
MODEL_PATH=checkpoints/we-dream-g1-latent-10kh \
  bash scripts/serve/serve.sh bf16
```

> BF16 inference requires a GPU with sufficient memory, such as an H100 80 GB. The full model does not fit a 32 GB RTX 5090.

**Client (control computer, shared by FP8 and BF16)**

```bash
conda activate we-dream-deploy
# Wait for the policy server and SONIC controller to be ready.
export SONIC_ENCODER_MODEL=third_party/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_encoder.onnx
export SONIC_ENCODER_VERSION=v1
PYTHONPATH=. python scripts/serve/g1_sonic_client.py \
  --policy-host 127.0.0.1 --policy-port 5000 --include-neck --action-only \
  --camera-host 192.168.123.164 --camera-port 5558 \
  --neck-state-zmq tcp://192.168.123.164:5560 \
  --prompt "pick up the banana and place it into the wooden box"
```

> For joint video/action inference, omit `--action-only` on the ordinary client and use `--warmup-mode both` or `normal` on the server. Joint inference needs additional GPU memory; the default 5090 preset targets action-only inference.

## 6. SONIC 1.1

For policies trained with SONIC 1.1 data, replace the controller's `./deploy.sh` command with:

```bash
./deploy.sh --input-type zmq --cp policy/sonic_v1_1/model \
  --obs-config policy/sonic_v1_1/observation_config.yaml real
```

Use the matching encoder in the client:

```bash
export SONIC_ENCODER_MODEL=third_party/GR00T-WholeBodyControl/gear_sonic_deploy/policy/sonic_v1_1/model_encoder.onnx
export SONIC_ENCODER_VERSION=v1_1
```

## 7. RTC prequantization

Prequantization reduces subsequent RTC server startup time. Export once on the GPU host, then start the server with `quant_serve.sh`; the RTC client command stays the same.

```bash
conda activate we-dream-deploy
# Export once for this model and quantization configuration.
PYTHONPATH=. python scripts/tools/export_prequant.py \
  --model-path checkpoints/we-dream-g1-latent-10kh \
  --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding

# Use this command for subsequent server starts.
MODEL_PATH=checkpoints/we-dream-g1-latent-10kh bash scripts/serve/quant_serve.sh
```

## 8. Parameter reference

**Server preset preview**

```bash
DRY_RUN=1 bash scripts/serve/serve.sh rtc-fp8
DRY_RUN=1 bash scripts/serve/serve.sh fp8
DRY_RUN=1 bash scripts/serve/serve.sh bf16
```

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

| Robot client setting | Effect |
|---|---|
| `--policy-host`, `--policy-port` | Policy server endpoint |
| `--prompt` | Task instruction |
| `--include-neck` | Final neck interface; enabled by default |
| `--action-only` | Skip future video denoising; omit to jointly predict video and actions. Only for non-RTC clients |
| `--execution-horizon 12` | RTC: replan cadence in executed actions, within a 24-action prediction |
| `--inference-delay 10` | RTC: guided-prefix delay in action ticks |
| `--guidance-weight 5.0` | RTC: prefix guidance strength |
| `--mask-schedule exponential` | RTC: guidance mask schedule |
| `--kv-scheme stride1` | RTC cache mode; must match server `RTC_STRIDE1=1` |
| `--camera-host/port` | Camera service endpoint; generic local defaults, replace for your robot |
| `--wbc-host/port/topic` | Measured body/hand state subscription |
| `--zmq-host/port/topic` | SONIC/WBC action publication |
| `--neck-pub-host/port`, `--neck-state-zmq` | Neck command publisher and measured-state subscriber |

> Use each client's `--help` for ancillary logging/stabilization options. The client rounds/clips the **SONIC token slice only** to steps of 0.0625 in [-0.625,0.625]; hand/neck channels retain their own interpretation. This control-token quantization is separate from model FP8 quantization.

## 9. Server startup and troubleshooting

The `rtc-fp8` launcher configures the stack limit, compile cache, quantization and action-only warmup. The Blackwell compatibility patch runs on model import; no manual Triton edit is needed.

- **5090 compilation segfault:** use the launcher so the stack limit is set, then check the Blackwell patch below. Leave repeated timed `faulthandler` stack dumps disabled during deep cold compilation.
- **Cold start appears stuck:** VAE/DiT compilation can take substantial time. Reuse the compile cache for subsequent starts; select a fresh cache directory after changing Torch/Triton or graph settings.
- **CUDA OOM on 5090:** use the complete action-only quantized preset and quantize blockwise during loading. Loading the full BF16 model first does not fit. Joint inference and diagnostic video dumps require additional memory.
- **Extension import failures:** follow the [installation instructions](../README.md#installation).

<details>
<summary>Check the Blackwell compilation patch</summary>

This imports code without loading checkpoint weights. The after-import result should be `sm_120`, and the final assertion should pass.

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

</details>
