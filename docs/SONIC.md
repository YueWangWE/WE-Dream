# SONIC robot stack

Real-robot runs combine the WE-Dream policy with the SONIC whole-body controller. WE-Dream predicts hand joints, neck angles and a 64-D SONIC motion token; SONIC's deploy decodes the token into whole-body joint targets on the G1. Policy server/client options are in [Deployment](DEPLOYMENT.md); hardware details are in [Hardware](HARDWARE.md).

The released WE-Dream G1 model uses **SONIC 1.0**: the `policy/release` controller and its `v1` encoder. Use the default commands below. The SONIC 1.1 alternatives apply only to policies trained with 1.1 data.

## 0. Components

Initialize the pinned SONIC submodule from the WE-Dream repository root:

```bash
git submodule update --init --recursive third_party/GR00T-WholeBodyControl
git -C third_party/GR00T-WholeBodyControl lfs pull
```

Follow the installation and model-download guides below using this checkout at `third_party/GR00T-WholeBodyControl`. Skip the guides' standalone repository-cloning step. Paths in those guides are relative to the SONIC checkout; commands below start from the WE-Dream repository root.

| Component | Runs on | Program | Environment | Setup |
|---|---|---|---|---|
| Camera and neck service | G1 onboard computer | `zed_server.py` (SONIC repo) | `zed` conda env on the G1 | [G1 camera and neck installation](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/ae8d56c709ee17318583d0005945101bb482fd1a/docs/source/getting_started/installation_g1_camera_neck.md) |
| Whole-body controller | Desktop | `gear_sonic_deploy/deploy.sh` (SONIC repo) | `gear_sonic_deploy/scripts/setup_env.sh` | [Deploy installation](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/ae8d56c709ee17318583d0005945101bb482fd1a/docs/source/getting_started/installation_deploy.md) and [model download](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/ae8d56c709ee17318583d0005945101bb482fd1a/docs/source/getting_started/download_models.md) |
| Policy server | Desktop | `scripts/serve/serve.sh` | `we-dream-deploy` | [Environment](ENVIRONMENT.md#rtx-5090--blackwell-deployment) |
| Robot client | Desktop | `scripts/serve/g1_sonic_client_rtc.py` or `g1_sonic_client.py` | `we-dream-deploy` | Same as the policy server |

Connect the desktop to the G1 over wired Ethernet and set the desktop's IP to `192.168.123.222` on the G1 subnet (G1: `192.168.123.164`). The commands below use these addresses.

## 1. G1 onboard: camera and neck

Copy `third_party/GR00T-WholeBodyControl/gear_sonic/scripts/zed_server.py` to the G1 and run it in the `zed` environment:

```bash
sudo chmod 777 /dev/ttyUSB0
conda activate zed
python zed_server.py --enable-neck-motor --pose-zmq tcp://192.168.123.222:5570
```

## 2. Desktop: whole-body controller

```bash
cd third_party/GR00T-WholeBodyControl/gear_sonic_deploy
source scripts/setup_env.sh
./deploy.sh --input-type zmq real
```

If the training data was collected with SONIC v1.1, run the v1.1 model instead:

```bash
cd third_party/GR00T-WholeBodyControl/gear_sonic_deploy
source scripts/setup_env.sh
./deploy.sh --input-type zmq --cp policy/sonic_v1_1/model --obs-config policy/sonic_v1_1/observation_config.yaml real
```

## 3. Policy server and client

Start the policy server and wait until it listens on port 5000:

```bash
conda activate we-dream-deploy
MODEL_PATH=checkpoints/we-dream-g1-latent-10kh bash scripts/serve/serve.sh rtc-fp8
```

For a faster start, export a prequantized snapshot once and serve from it:

```bash
conda activate we-dream-deploy
PYTHONPATH=. python scripts/tools/export_prequant.py \
  --model-path checkpoints/we-dream-g1-latent-10kh \
  --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding
MODEL_PATH=checkpoints/we-dream-g1-latent-10kh bash scripts/serve/quant_serve.sh
```

Start the RTC client with the SONIC 1.0 encoder:

```bash
conda activate we-dream-deploy
export SONIC_ENCODER_MODEL=third_party/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_encoder.onnx
export SONIC_ENCODER_VERSION=v1
PYTHONPATH=. python scripts/serve/g1_sonic_client_rtc.py \
  --policy-host 127.0.0.1 --policy-port 5000 --include-neck \
  --camera-host 192.168.123.164 --camera-port 5558 \
  --neck-state-zmq tcp://192.168.123.164:5560 \
  --prompt "pick up the gray hippo toy and place it into the orange bowl" \
  --execution-horizon 12 --inference-delay 10 --guidance-weight 5.0 --kv-scheme stride1
```

If the training data was collected with SONIC v1.1, start the client with the v1.1 encoder instead:

```bash
conda activate we-dream-deploy
export SONIC_ENCODER_MODEL=third_party/GR00T-WholeBodyControl/gear_sonic_deploy/policy/sonic_v1_1/model_encoder.onnx
export SONIC_ENCODER_VERSION=v1_1
PYTHONPATH=. python scripts/serve/g1_sonic_client_rtc.py \
  --policy-host 127.0.0.1 --policy-port 5000 --include-neck \
  --camera-host 192.168.123.164 --camera-port 5558 \
  --neck-state-zmq tcp://192.168.123.164:5560 \
  --prompt "pick the white toy and turn left and walk and throw it into the trash can" \
  --execution-horizon 12 --inference-delay 10 --guidance-weight 5.0 --kv-scheme stride1
```

## 4. Start and stop sequence

1. **G1**: start `zed_server.py`.
2. Desktop: start the policy server and wait for port 5000.
3. Desktop: start `deploy.sh` and press `y` at its confirmation prompt.
4. Desktop: start the client.
5. In the deploy terminal press `]`; the robot stands. Then press `Enter`; the robot follows the policy.

To stop: press `Enter` in the deploy terminal, stop the client with `Ctrl-C`, press `o` in the deploy terminal, then stop `zed_server.py`.
