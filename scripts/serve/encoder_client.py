"""SONIC motion encoder for g1 mode, run on CPU through onnxruntime.

The robot clients use it to turn the measured robot state into a 64-D hold token
when a predicted action chunk runs out. Use the encoder of the SONIC model that
deploy.sh runs: version "v1" for the release model, "v1_1" for SONIC v1.1.
"""
import os

import numpy as np
from scipy.spatial.transform import Rotation

# Per-version input layout for g1 mode. Only the mode id, 10 frames of joint
# positions/velocities and 10 anchor orientations are filled; the rest is zero.
# v1_1 drops 11 root-height dims and uses heading-normalized anchors.
OBS_LAYOUTS = {
    "v1": {"obs_dim": 1762, "anchor_offset": 601, "heading": False},
    "v1_1": {"obs_dim": 1751, "anchor_offset": 584, "heading": True},
}


def _rotation(q_wxyz):
    q = np.asarray(q_wxyz, dtype=np.float64)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def anchor_orientation_6d(ref_quat, robot_quat, heading=False):
    """First two columns, row-major, of inv(robot) * ref.

    With heading=True, robot is replaced by its yaw-only rotation (SONIC v1.1).
    """
    robot = _rotation(robot_quat)
    if heading:
        m = robot.as_matrix()
        robot = Rotation.from_euler("z", np.arctan2(m[1, 0], m[0, 0]))
    return (robot.inv() * _rotation(ref_quat)).as_matrix()[:, :2].reshape(6).astype(np.float32)


class EncoderClient:
    NUM_JOINTS = 29
    NUM_FRAMES = 10

    def __init__(self, model_path: str, mode: int = 0, version: str = "v1"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Encoder model not found: {model_path}")
        if version not in OBS_LAYOUTS:
            raise ValueError(f"Unknown encoder version {version!r}; expected one of {list(OBS_LAYOUTS)}")
        import onnxruntime as ort

        layout = OBS_LAYOUTS[version]
        self._mode = mode
        self._obs_dim = layout["obs_dim"]
        self._anchor_offset = layout["anchor_offset"]
        self._heading = layout["heading"]

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(model_path, sess_options=options)
        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        self._output_name = self._session.get_outputs()[0].name
        model_dim = model_input.shape[-1]
        if isinstance(model_dim, int) and model_dim != self._obs_dim:
            raise ValueError(
                f"Encoder input dim mismatch: model expects {model_dim}, version {version!r} "
                f"builds {self._obs_dim}. Check SONIC_ENCODER_MODEL and SONIC_ENCODER_VERSION.")
        print(f"[EncoderClient] Loaded {model_path} (version={version})")

    def _build_obs(self, joint_pos, joint_vel, body_quat):
        joint_pos = np.asarray(joint_pos, dtype=np.float32).reshape(self.NUM_FRAMES, self.NUM_JOINTS)
        joint_vel = np.asarray(joint_vel, dtype=np.float32).reshape(self.NUM_FRAMES, self.NUM_JOINTS)
        body_quat = np.asarray(body_quat, dtype=np.float32).reshape(self.NUM_FRAMES, 4)

        obs = np.zeros(self._obs_dim, dtype=np.float32)
        obs[0] = float(self._mode)  # mode id, not one-hot
        obs[4:294] = joint_pos.reshape(-1)
        obs[294:584] = joint_vel.reshape(-1)
        # Anchors are relative to frame 0, the current reference.
        for i in range(self.NUM_FRAMES):
            start = self._anchor_offset + 6 * i
            obs[start:start + 6] = anchor_orientation_6d(body_quat[i], body_quat[0], self._heading)
        return obs

    def encode(self, joint_pos, joint_vel, body_quat) -> np.ndarray:
        """Encode (10, 29) joint positions, (10, 29) velocities and (10, 4) wxyz quats.

        To hold the current state, repeat the measured pose and base quat for all
        10 frames with zero velocity. Returns a (64,) float32 token.
        """
        obs = self._build_obs(joint_pos, joint_vel, body_quat)[None]
        token = self._session.run([self._output_name], {self._input_name: obs})[0]
        return np.asarray(token, dtype=np.float32).reshape(-1)
