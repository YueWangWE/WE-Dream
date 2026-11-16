# G1 teleoperation and recording

Install the pinned [SONIC components](DEPLOYMENT.md), [Pico teleoperation environment](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/ae8d56c709ee17318583d0005945101bb482fd1a/docs/source/getting_started/vr_teleop_setup.md) and [recording environment](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/ae8d56c709ee17318583d0005945101bb482fd1a/docs/source/tutorials/data_collection.md#one-time-setup-workstation) before running the programs below.

The control computer connects to the G1 over wired Ethernet, using `192.168.123.222` and `192.168.123.164`, respectively. The Pico, G1 and control computer also share a WiFi network for body tracking and the headset video stream.

| Port | From → to | Content |
|---|---|---|
| 5555 | camera → recorder | ZED left RGB (msgpack) |
| 5556 | teleop → deploy, recorder | Body pose and mode commands, Protocol v4 |
| 5557 | deploy → recorder | Measured robot state and motion token (`g1_debug`) |
| 5559 | camera → viewer | Live view |
| 5560 | neck → recorder | Measured neck `[yaw, pitch]` |
| 5570 | teleop → neck, recorder | Neck command `[yaw, pitch]` |

## 1. G1 onboard: camera and neck

Copy `third_party/GR00T-WholeBodyControl/gear_sonic/scripts/zed_server.py` to the G1 and run it in the `zed` environment:

```bash
sudo chmod 777 /dev/ttyUSB0
export LD_PRELOAD=/lib/aarch64-linux-gnu/libffi.so.7
conda activate zed
python zed_server.py \
  --enable-pico --pico-ip <pico-ip> \
  --enable-neck-motor \
  --pose-zmq tcp://192.168.123.222:5570
```

`--enable-pico` streams the ZED stereo image to the headset; `LD_PRELOAD` is needed for that stream.

## 2. Control computer

Start each program in its own terminal, from the WE-Dream repository root, in this order.

XRoboToolkit service:

```bash
sudo bash /opt/apps/roboticsservice/runService.sh
```

Whole-body controller (SONIC 1.0, matching the released WE-Dream G1 model):

```bash
cd third_party/GR00T-WholeBodyControl/gear_sonic_deploy
source scripts/setup_env.sh
./deploy.sh --input-type zmq_manager real
```

<details>
<summary>SONIC 1.1</summary>

To record SONIC 1.1 data, replace the `./deploy.sh` command above with:

```bash
./deploy.sh --cp policy/sonic_v1_1/model \
  --obs-config policy/sonic_v1_1/observation_config.yaml \
  --input-type zmq_manager real
```

</details>

Body, hand and neck teleop:

```bash
source third_party/GR00T-WholeBodyControl/.venv_teleop/bin/activate
python third_party/GR00T-WholeBodyControl/gear_sonic/scripts/pico_manager_thread_server.py --manager
```

The Pico triggers open and close the Dex3 hands. The neck follows the head while the robot follows the operator (POSE mode) and holds `(0, 0)` otherwise; the neck command is the head rotation relative to the chest, scaled by 1.5. Add `--no_neck` to leave the neck out.

Recorder:

```bash
source third_party/GR00T-WholeBodyControl/.venv_data_collection/bin/activate
python third_party/GR00T-WholeBodyControl/gear_sonic/scripts/run_data_exporter.py \
  --task-prompt "pick up the cup" \
  --data-collection-frequency 30 \
  --camera-host 192.168.123.164 \
  --ego-view-height 376 --ego-view-width 672 \
  --record-neck \
  --neck-state-zmq-host 192.168.123.164
```

To record without the neck, add `--no_neck` to the teleop command and remove `--record-neck` and `--neck-state-zmq-host <address>` from the recorder command.

Optional live view:

```bash
source third_party/GR00T-WholeBodyControl/.venv_teleop/bin/activate
python third_party/GR00T-WholeBodyControl/gear_sonic/scripts/test_viewer.py \
  --server 192.168.123.164 --port 5559 --show-stereo
```

## 3. Teleoperate and record

All keys go to the `pico_manager_thread_server.py` terminal and act immediately, without Enter.

| Key | Action |
|---|---|
| `]` | Start the controller in PLANNER mode and calibrate VR (operator stands still) |
| `Enter` | Toggle POSE (robot follows the operator) and PLANNER |
| `s` or `q` | Toggle recording: start, or stop and save |
| `d` | Discard the current recording |
| `r` | Toggle holding the neck at `(0, 0)` |

To stop, press `o` in the deploy terminal.

## 4. Recorded dataset

Recordings use LeRobot v2.1 and are saved to `outputs/<YYYY-MM-DD-HH-MM-SS>/` under the launch directory by default. Each recording is one episode. Use `--dataset-name` and `--root-output-dir` to change the name and parent directory.

```text
<dataset>/
  meta/
    info.json             # version, fps, feature definitions, deploy configuration at record time
    modality.json         # slices of each feature (state / action / video / annotation groups)
    episodes.jsonl        # per episode: index, task, length
    episodes_stats.jsonl  # per-episode statistics
    tasks.jsonl           # task text (--task-prompt)
  data/chunk-000/episode_000000.parquet                   # one row per frame
  videos/chunk-000/observation.images.ego_view/episode_000000.mp4
```

Before post-training, [convert the recordings](G1_FINETUNE.md#convert-selected-training-recordings) to WE-Dream format.

- `codebase_version` is `v2.1`, up to 1000 episodes per chunk.
- 30 fps; `timestamp` advances by 1/30 s.
- Video: H.264, yuv420p, 672×376 (ZED VGA, no padding); the frame count equals the parquet row count.

### Observations

| Field | Type | Size | Contents |
|---|---|---|---|
| `observation.images.ego_view` | video | 376×672×3 | ZED left RGB |
| `observation.state` | float64 | 43 | Measured joint positions, order below |
| `observation.eef_state` | float64 | 14 | Left/right wrist position (3) + quaternion wxyz (4), from FK |
| `observation.root_orientation` | float64 | 4 | IMU base quaternion, wxyz |
| `observation.projected_gravity` | float64 | 3 | Gravity direction in the base frame |
| `observation.cpp_rotation_offset` | float64 | 4 | Deploy reference root rotation offset, wxyz |
| `observation.init_base_quat` | float64 | 4 | Base quaternion at heading initialization, wxyz |
| `observation.neck_state` | float64 | 2 | Measured neck motors `[yaw, pitch]`, radians |

Order of the 43 dimensions of `observation.state` and `action.wbc` (groups in `modality.json`):

| Slice | Group | Joints |
|---|---|---|
| 0:6 | left_leg | hip pitch/roll/yaw, knee, ankle pitch/roll |
| 6:12 | right_leg | same as left_leg |
| 12:15 | waist | yaw, roll, pitch |
| 15:22 | left_arm | shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw |
| 22:29 | left_hand | index 0/1, middle 0/1, thumb 0/1/2 |
| 29:36 | right_arm | same as left_arm |
| 36:43 | right_hand | same as left_hand |

### Actions

| Field | Type | Size | Contents |
|---|---|---|---|
| `action.wbc` | float64 | 43 | Joint targets from the previous WBC policy step, same order as `observation.state` |
| `action.motion_token` | float64 | 64 | SONIC encoder motion token |
| `action.neck` | float64 | 2 | Neck command `[yaw, pitch]`, radians (head angle × 1.5) |

> `observation.neck_state` is in the motor frame: its pitch has the opposite sign of `action.neck` pitch; yaw has the same sign.

### Teleop inputs

| Field | Type | Size | Contents |
|---|---|---|---|
| `teleop.stream_mode` | int32 | 1 | 0 OFF, 1 POSE, 2 PLANNER, 3 PLANNER_FROZEN_UPPER_BODY, 4 POSE_PAUSE, 5 PLANNER_VR_3PT |
| `teleop.smpl_joints` | float32 | 72 | SMPL 24 joint positions (24×3) |
| `teleop.smpl_pose` | float32 | 63 | SMPL 21 joint axis-angles (21×3) |
| `teleop.body_quat_w` | float32 | 4 | Body root orientation, wxyz |
| `teleop.target_body_orientation` | float32 | 6 | Target body orientation (first two rotation-matrix columns) |
| `teleop.left_hand_joints` / `right_hand_joints` | float32 | 7 | Dex3 hand commands (Pico triggers) |
| `teleop.left_wrist_joints` / `right_wrist_joints` | float32 | 3 | Wrist roll / pitch / yaw |
| `teleop.smpl_frame_index` | int64 | 1 | Teleop stream frame index |
| `teleop.delta_heading` | float64 | 1 | Heading increment |
| `teleop.planner_mode` | int32 | 1 | Planner locomotion mode (0 = idle) |
| `teleop.planner_movement` / `planner_facing` | float32 | 3 | Planner movement / facing direction |
| `teleop.planner_speed` / `planner_height` | float32 | 1 | -1 means default |
| `teleop.vr_3pt_position` | float32 | 9 | Left wrist, right wrist, neck positions |
| `teleop.vr_3pt_orientation` | float32 | 18 | Left wrist, right wrist, neck orientations (6 each) |

### Index

`timestamp` (s), `frame_index` (within the episode), `episode_index`, `index` (global), `task_index`.

- SMPL fields hold values only in POSE / POSE_PAUSE with fresh data (< 100 ms); other frames are zero (`body_quat_w` is the identity quaternion).
- Planner fields hold values only in PLANNER_VR_3PT; other frames hold defaults.
- `action.motion_token` belongs to the SONIC model in `meta/info.json` `script_config` (e.g. `policy/sonic_v1_1/...`); replay and deploy the data with that model.
