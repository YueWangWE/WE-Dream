# G1 hardware

Robot services and their startup order are in [SONIC robot stack](SONIC.md). Install the [inference environment](ENVIRONMENT.md#rtx-5090--blackwell-deployment) and download the [G1 model](CHECKPOINTS.md#g1-finetuned-models). Policy-server/client commands and model settings are in [Deployment](DEPLOYMENT.md). For inference without robot hardware, use the [recorded-data client](DEPLOYMENT.md#open-loop-client-no-robot).

## Hardware configuration

| Component | Configuration |
|---|---|
| Robot | Unitree G1, 29 body DOF |
| Onboard computer | aarch64; runs the camera and neck service |
| Hands | Two 7-DOF Dex3-1 hands (thumb 3, index 2, middle 2), driven by the [SONIC](https://nvlabs.github.io/GEAR-SONIC/) C++ deploy over Unitree DDS (`rt/dex3/{left,right}/cmd`, `.../state`) |
| Neck | Two-DOF [TWIST2](https://yanjieze.com/TWIST2/) neck, two Dynamixel X-series motors |
| Camera | Neck-mounted ZED Mini stereo camera (`pyzed`) |
| Policy inference | One RTX 5090 (32 GB) |
| Desktop | Runs the SONIC deploy and the robot client; does not need the RTX 5090 |
| Network | Wired Ethernet: G1 `192.168.123.164`, desktop `192.168.123.222`. WiFi is needed only for VR teleoperation |

## Neck

Constants in `zed_server.py`:

| Setting | Value |
|---|---|
| Serial port / baud | `/dev/ttyUSB0` / 2,000,000 (`sudo chmod 777 /dev/ttyUSB0` after each boot) |
| Motor IDs | 0 = yaw, 1 = pitch |
| Resolution | 4096 ticks per revolution |
| Zero position | yaw 1897 ticks, pitch 3275 ticks |
| Limits | yaw ±60°, pitch ±45° (clamped) |
| Control | 50 Hz, low-pass alpha 0.3 |
| Command-to-motor sign | yaw +1, pitch −1 |

The measured angles on port 5560 are in the motor frame, so measured pitch has the opposite sign of the commanded pitch. This matches the recorded training data.

## Camera

`zed_server.py` defaults: VGA resolution (672×376 per eye), 30 FPS, depth off, JPEG quality 80 (RGB) and 60 (stereo). The policy uses the left RGB image.

> **Preprocessing:** the G1 training videos and both clients pad the 672×376 image with 8 black rows at the bottom (672×384).
