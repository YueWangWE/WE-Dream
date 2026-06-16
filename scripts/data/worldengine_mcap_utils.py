#!/usr/bin/env python3
"""Shared helpers for the WorldEngine (Safari "Ara") mcap pipeline.

The WorldEngine human-demo capture stores everything as protobuf/jsonschema
messages inside a single ``*.mcap`` file per recording segment. One mcap file ==
one episode. All topics are frame-locked at 30 Hz with identical ``log_time``s,
so frames align by index after sorting on ``log_time``.

Key topics (see ``Full_Human_demo.json`` layout for the full list):

| topic                                | schema / enc            | meaning                              |
|--------------------------------------|-------------------------|--------------------------------------|
| ``/image/camera/down/lview/image``   | foxglove.CompressedVideo (av1) | **canonical video** = headcam undistorted + cropped (1280x720) |
| ``/image/camera/down/lview/intrinsics`` | foxglove.CameraCalibration | rectified pinhole (plumb_bob, D=0) |
| ``/image/camera/down/lview/extrinsics`` | foxglove.FrameTransform | per-frame pelvis->camera pose (left_down_headcam_1) |
| ``/headcam_original/image``          | foxglove.CompressedVideo (av1) | raw wide-angle egocentric (distorted, 1920x1080) |
| ``/hand/tracking/{left,right}``      | safari_sdk ... Trackers | 21 named 3D hand keypoints + wrist quat (pelvis) |
| ``/scene/optim/result/skeleton/{l,r}hand`` | foxglove.SceneUpdate | same 21 joints as /hand/tracking (LINE_LIST) |
| ``/scene/optim/result/wrist-pose/{l,r}hand`` | foxglove.PoseInFrame | optimized wrist pose (== /hand/tracking wrist) |
| ``/plot/optim/root/refs/{l,r}hand``  | jsonschema              | per-hand per-frame quality incl. ``trusted`` |
| ``/plot/confidence``                 | jsonschema              | per-hand triangulation confidence    |
| ``/session``                         | safari_sdk Session      | device / capture metadata            |

DATA-SOURCE DECISIONS (set with the vendor, 2026-06):
  * **Video / camera**: use ``down/lview`` -- it is the headcam *undistorted +
    cropped*, so its intrinsics are a clean rectified pinhole (D=0) and projecting
    3D keypoints with the per-frame ``.../lview/extrinsics`` reproduces the
    vendor's own 2D annotations to **0 px**. (The raw headcam needs Brown-Conrady
    distortion and drifts ~70 px at the edges; we no longer use it for projection.)
  * **Keypoints** (wrist + 5 fingertips, 3D pelvis frame): read from
    ``/hand/tracking/*`` -- numerically identical to ``/scene/optim/result/
    skeleton/*`` but cleanly named/ordered (21 joints).
  * **Wrist orientation**: re-derived from the 21 joint positions with a single
    geometric convention applied identically to both hands (see
    :func:`wrist_orientation_R_from_joints`), reproducing the Safari-SDK delivery.
    The wrist quat stored in the internal mcap is MANO ``root_orient`` and is
    left/right-inconsistent (the left is a mirror with no handedness fix), so we
    do NOT use it.

All hand keypoints/poses live in the **pelvis** frame. We transform them to the
**down/lview camera frame** using that camera's per-frame extrinsics (pelvis acts
as the "world" frame here).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# ---- Topic constants -------------------------------------------------------
DOWN_LVIEW_TOPIC = "/image/camera/down/lview/image"
DOWN_RVIEW_TOPIC = "/image/camera/down/rview/image"
HEADCAM_TOPIC = "/headcam_original/image"
# Canonical video for the hand pipeline = down/lview (rectified headcam).
DEFAULT_VIDEO_TOPIC = DOWN_LVIEW_TOPIC
HEAD_POSE_TOPIC = "/scene/head/pose"
CAMERA_POSE_TOPIC = "/scene/slam/camera_pose"
LEFT_HAND_TOPIC = "/hand/tracking/left"
RIGHT_HAND_TOPIC = "/hand/tracking/right"
CONFIDENCE_TOPIC = "/plot/confidence"
# Per-hand per-frame quality (json); we use the ``trusted`` field for bad-frame.
TRUST_TOPIC = {"left": "/plot/optim/root/refs/lhand", "right": "/plot/optim/root/refs/rhand"}
SESSION_TOPIC = "/session"

# Intrinsics topic per video topic (foxglove.CameraCalibration / SensorCalibration).
INTRINSICS_TOPIC = {
    HEADCAM_TOPIC: "/headcam_original/intrinsics",
    DOWN_LVIEW_TOPIC: "/image/camera/down/lview/intrinsics",
    DOWN_RVIEW_TOPIC: "/image/camera/down/rview/intrinsics",
}

# Per-frame camera pose source for each video topic. The down cams publish a
# foxglove.FrameTransform (pelvis -> camera) every frame; the raw headcam falls
# back to /scene/head/pose (a PoseInFrame). Reading the camera's OWN extrinsics
# (not the head pose) reprojects the vendor 2D annotations to 0 px.
CAMERA_POSE_SOURCE = {
    DOWN_LVIEW_TOPIC: ("/image/camera/down/lview/extrinsics", "frame_transform"),
    DOWN_RVIEW_TOPIC: ("/image/camera/down/rview/extrinsics", "frame_transform"),
    HEADCAM_TOPIC: (HEAD_POSE_TOPIC, "pose_in_frame"),
}

# 21 named keypoints per hand (MediaPipe / MANO ordering). Fingertips are *_tip.
FINGERTIP_NAMES = ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]
# Base joints used to re-derive the unified wrist frame (vendor delivery convention).
WRIST_BASIS_NAMES = {"thumb": "thumb_cmc", "middle": "middle_mcp", "pinky": "pinky_mcp"}

HAND_ACTION_DIM = 48

EMBODIMENT = "worldengine_ara"


def stable_episode_uid(mcap_path: str | Path) -> str:
    """Stable episode uid derived from the mcap filename stem.

    The capture filenames are long but globally unique, so the stem is a safe
    deterministic uid. Kept as-is so it round-trips through index / export /
    extract without collisions.
    """
    return Path(mcap_path).stem


# ---- Quaternion / rotation helpers ----------------------------------------
def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (x, y, z, w) to 3x3 rotation matrix.

    foxglove + safari_sdk both store orientation as (x, y, z, w).
    """
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """First two columns of a rotation matrix → 6-D continuous representation."""
    return np.concatenate([R[..., :3, 0], R[..., :3, 1]], axis=-1)


def _unit(v: np.ndarray, eps: float = 1e-8) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= eps:
        return None
    return v / n


def wrist_orientation_R_from_joints(
    wrist: np.ndarray, thumb_base: np.ndarray, middle_base: np.ndarray, pinky_base: np.ndarray,
) -> np.ndarray | None:
    """Re-derive a unified wrist rotation (3x3) from hand-joint positions.

    Reproduces the Safari-SDK *delivery* convention, applied identically to both
    hands (handedness is already encoded in the joint positions):

        z = wrist - middle_mcp        (points toward the forearm / hand root)
        x = thumb_base - pinky_base   (orthogonalized against z)
        y = z x x                     (right-handed)

    The wrist quaternion stored in the internal mcap is MANO ``root_orient`` and
    is left/right-inconsistent, so we recompute instead. Returns columns
    ``[x, y, z]`` in the same frame the input positions live in (pelvis), or
    ``None`` if the keypoints are degenerate (caller should fall back).
    """
    z = _unit(wrist - middle_base)
    if z is None:
        return None
    x = _unit(thumb_base - pinky_base)
    if x is None:
        return None
    x = _unit(x - float(np.dot(x, z)) * z)
    if x is None:
        return None
    y = _unit(np.cross(z, x))
    if y is None:
        return None
    x = _unit(np.cross(y, z))
    if x is None:
        return None
    y = _unit(np.cross(z, x))
    if y is None:
        return None
    return np.column_stack([x, y, z])


# ---- mcap reading ----------------------------------------------------------
def _make_proto_reader(f):
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    return make_reader(f, decoder_factories=[DecoderFactory()])


def read_episode_meta(mcap_path: str | Path, video_topic: str = DEFAULT_VIDEO_TOPIC) -> dict[str, Any]:
    """Read lightweight metadata for one mcap (no full decode of video frames).

    Returns a dict with num_frames, fps, width, height, device_type, etc.
    """
    from google.protobuf.json_format import MessageToDict

    mcap_path = str(mcap_path)
    intr_topic = INTRINSICS_TOPIC.get(video_topic, "")
    out: dict[str, Any] = {
        "episode_uid": stable_episode_uid(mcap_path),
        "mcap_path": mcap_path,
        "video_topic": video_topic,
        "embodiment": EMBODIMENT,
        "has_front_camera": False,
        "num_frames": -1,
        "fps": 0.0,
        "image_width": -1,
        "image_height": -1,
        "device_type": "",
        "session_log_type": "",
        "error": "",
    }

    # Channel message counts + time range come from the summary (cheap).
    with open(mcap_path, "rb") as f:
        from mcap.reader import make_reader
        reader = make_reader(f)
        summary = reader.get_summary()
        topic_by_cid = {cid: ch.topic for cid, ch in summary.channels.items()}
        counts = {}
        if summary.statistics:
            for cid, cnt in summary.statistics.channel_message_counts.items():
                counts[topic_by_cid.get(cid, "")] = cnt
        n_video = int(counts.get(video_topic, 0))
        out["num_frames"] = n_video
        out["has_left_hand"] = counts.get(LEFT_HAND_TOPIC, 0) > 0
        out["has_right_hand"] = counts.get(RIGHT_HAND_TOPIC, 0) > 0
        out["has_front_camera"] = n_video > 0
        if summary.statistics and n_video > 1:
            span_s = (summary.statistics.message_end_time - summary.statistics.message_start_time) / 1e9
            if span_s > 0:
                out["fps"] = round((n_video - 1) / span_s, 3)

    # Intrinsics + session via a single decoded pass over a couple topics.
    want = [t for t in [intr_topic, SESSION_TOPIC] if t]
    if want:
        seen: set[str] = set()
        with open(mcap_path, "rb") as f:
            reader = _make_proto_reader(f)
            for _schema, channel, _message, proto in reader.iter_decoded_messages(topics=want):
                if channel.topic in seen:
                    continue
                seen.add(channel.topic)
                d = MessageToDict(proto, preserving_proto_field_name=True)
                if channel.topic == intr_topic:
                    w, h = _intrinsics_wh(d)
                    out["image_width"], out["image_height"] = w, h
                elif channel.topic == SESSION_TOPIC:
                    for lab in d.get("labels", []):
                        k = lab.get("key")
                        if k == "device_type":
                            out["device_type"] = str(lab.get("label_value", ""))
                        elif k == "session_log_type":
                            out["session_log_type"] = str(lab.get("label_value", ""))
                if len(seen) == len(want):
                    break
    return out


def _intrinsics_wh(d: dict[str, Any]) -> tuple[int, int]:
    """Extract (width, height) from foxglove.CameraCalibration or safari SensorCalibration."""
    # foxglove.CameraCalibration
    if "width" in d and "height" in d:
        return int(d["width"]), int(d["height"])
    # safari_sdk.protos.SensorCalibration
    for si in d.get("sensor_intrinsics", []):
        ph = si.get("pinhole_camera", {})
        if "image_width" in ph:
            return int(ph["image_width"]), int(ph["image_height"])
    return -1, -1


def read_camera_intrinsics(
    mcap_path: str | Path, video_topic: str = DEFAULT_VIDEO_TOPIC
) -> dict[str, Any] | None:
    """Read the pinhole intrinsics (+ Brown-Conrady distortion) for ``video_topic``.

    Returns {fx, fy, cx, cy, width, height, dist:[k1,k2,p1,p2]} (dist may be all
    zeros if absent), or None if the intrinsics topic is missing.
    """
    from google.protobuf.json_format import MessageToDict

    intr_topic = INTRINSICS_TOPIC.get(video_topic, "")
    if not intr_topic:
        return None
    with open(mcap_path, "rb") as f:
        reader = _make_proto_reader(f)
        for _schema, channel, _message, proto in reader.iter_decoded_messages(topics=[intr_topic]):
            d = MessageToDict(proto, preserving_proto_field_name=True)
            # safari_sdk SensorCalibration (headcam): sensor_intrinsics[].pinhole_camera
            for si in d.get("sensor_intrinsics", []):
                ph = si.get("pinhole_camera", {})
                if "fx" in ph:
                    bc = ph.get("brown_conrady", {})
                    return {
                        "fx": float(ph["fx"]), "fy": float(ph["fy"]),
                        "cx": float(ph["cx"]), "cy": float(ph["cy"]),
                        "width": int(ph.get("image_width", -1)),
                        "height": int(ph.get("image_height", -1)),
                        "dist": [float(bc.get(k, 0.0)) for k in ("k1", "k2", "p1", "p2")],
                    }
            # foxglove.CameraCalibration (down cams): K = [fx,0,cx, 0,fy,cy, 0,0,1]
            K = d.get("K") or d.get("k")
            if K and len(K) >= 9:
                D = d.get("D") or d.get("d") or []
                return {
                    "fx": float(K[0]), "fy": float(K[4]),
                    "cx": float(K[2]), "cy": float(K[5]),
                    "width": int(d.get("width", -1)), "height": int(d.get("height", -1)),
                    "dist": [float(x) for x in (list(D) + [0, 0, 0, 0])[:4]],
                }
            break
    return None


def read_video_obus(mcap_path: str | Path, video_topic: str = DEFAULT_VIDEO_TOPIC) -> list[bytes]:
    """Return per-frame compressed (av1 OBU) payloads in log_time order.

    Concatenating these bytes yields an AV1 low-overhead OBU bitstream that
    ffmpeg can remux losslessly: ``ffmpeg -f obu -r <fps> -i x.obu -c copy out.mp4``.
    """
    frames: list[tuple[int, bytes]] = []
    with open(mcap_path, "rb") as f:
        reader = _make_proto_reader(f)
        for _schema, _channel, message, proto in reader.iter_decoded_messages(topics=[video_topic]):
            frames.append((message.log_time, bytes(proto.data)))
    frames.sort(key=lambda x: x[0])
    return [b for _, b in frames]


def read_hand_episode(
    mcap_path: str | Path,
    video_topic: str = DEFAULT_VIDEO_TOPIC,
    left_wrist_orient: str = "recompute",
    right_wrist_orient: str = "stored",
    use_trusted: bool = True,
) -> dict[str, Any] | None:
    """Decode one mcap into per-frame hand arrays in the **camera frame** source.

    Frames are defined by the ``video_topic`` timeline (sorted log_time). All
    frame-locked topics share identical log_times, so each frame's camera pose
    and hand keypoints are looked up by exact log_time.

    The camera pose is read from that camera's OWN per-frame extrinsics (for the
    down cams; reprojects vendor 2D annotations to 0 px). ``video_topic`` selects
    the camera; see ``CAMERA_POSE_SOURCE`` / ``INTRINSICS_TOPIC``.

    Wrist orientation: ``{left,right}_wrist_orient`` in {"recompute","stored"}.
    Defaults are left="recompute", right="stored": the stored RIGHT quaternion is
    already in the target convention we want, while the stored LEFT is a broken
    MANO mirror, so the left is re-derived from joints (a small local-frame fix to
    align the recomputed left onto the right/target convention is TBD via viz).

    Returns a dict of numpy arrays, or None if required topics are missing:
      - num_frames: int
      - R_w2c (N,3,3), t_w2c (N,3): pelvis(world)->camera transform
      - left/right: wrist_pos (N,3), wrist_R_world (N,3,3), fingertips (N,5,3),
        valid (N,) bool
      - conf_left (N,), conf_right (N,)
    """
    import json as _json

    cam_topic, cam_kind = CAMERA_POSE_SOURCE.get(video_topic, (HEAD_POSE_TOPIC, "pose_in_frame"))
    orient_mode = {"left": left_wrist_orient, "right": right_wrist_orient}

    video_times: list[int] = []
    campose: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    hands: dict[str, dict[int, dict[str, Any]]] = {"left": {}, "right": {}}

    proto_topics = [video_topic, cam_topic, LEFT_HAND_TOPIC, RIGHT_HAND_TOPIC]
    status_active_val: dict[str, int] = {}

    with open(mcap_path, "rb") as f:
        reader = _make_proto_reader(f)
        for _schema, channel, message, proto in reader.iter_decoded_messages(topics=proto_topics):
            lt = message.log_time
            topic = channel.topic
            if topic == video_topic:
                video_times.append(lt)
            elif topic == cam_topic:
                if cam_kind == "frame_transform":
                    p, o = proto.translation, proto.rotation
                else:  # pose_in_frame
                    p, o = proto.pose.position, proto.pose.orientation
                campose[lt] = (
                    np.array([p.x, p.y, p.z], dtype=np.float64),
                    np.array([o.x, o.y, o.z, o.w], dtype=np.float64),
                )
            elif topic in (LEFT_HAND_TOPIC, RIGHT_HAND_TOPIC):
                side = "left" if topic == LEFT_HAND_TOPIC else "right"
                hands[side][lt] = _parse_trackers(proto, side, status_active_val)

    if not video_times or not campose:
        return None

    video_times.sort()
    n = len(video_times)

    R_w2c = np.tile(np.eye(3, dtype=np.float64), (n, 1, 1))
    t_w2c = np.zeros((n, 3), dtype=np.float64)
    out_hands: dict[str, dict[str, np.ndarray]] = {}
    for side in ("left", "right"):
        out_hands[side] = {
            "wrist_pos": np.zeros((n, 3), dtype=np.float64),
            "wrist_R_world": np.tile(np.eye(3, dtype=np.float64), (n, 1, 1)),
            "fingertips": np.zeros((n, 5, 3), dtype=np.float64),
            "valid": np.zeros((n,), dtype=bool),
        }

    for i, lt in enumerate(video_times):
        cp = campose.get(lt)
        if cp is not None:
            t_c2w, q_c2w = cp
            R_c2w = quat_xyzw_to_rotmat(q_c2w)
            R_w2c[i] = R_c2w.T
            t_w2c[i] = -R_c2w.T @ t_c2w
        for side in ("left", "right"):
            h = hands[side].get(lt)
            if h is None or not h["valid"]:
                continue
            out_hands[side]["wrist_pos"][i] = h["wrist_pos"]
            out_hands[side]["fingertips"][i] = h["fingertips"]
            out_hands[side]["wrist_R_world"][i] = _resolve_wrist_R(h, orient_mode[side])
            out_hands[side]["valid"][i] = True

    # Per-hand confidence + trusted flags (jsonschema topics, decode raw json).
    conf = {"left": np.ones((n,), dtype=np.float64), "right": np.ones((n,), dtype=np.float64)}
    trusted = {"left": np.ones((n,), dtype=bool), "right": np.ones((n,), dtype=bool)}
    time_to_idx = {lt: i for i, lt in enumerate(video_times)}
    json_topics = [CONFIDENCE_TOPIC, TRUST_TOPIC["left"], TRUST_TOPIC["right"]]
    with open(mcap_path, "rb") as f:
        from mcap.reader import make_reader
        reader = make_reader(f)
        for _schema, channel, message in reader.iter_messages(topics=json_topics):
            i = time_to_idx.get(message.log_time)
            if i is None:
                continue
            try:
                d = _json.loads(message.data)
            except Exception:
                continue
            if channel.topic == CONFIDENCE_TOPIC:
                if "left" in d:
                    conf["left"][i] = float(d["left"])
                if "right" in d:
                    conf["right"][i] = float(d["right"])
            elif channel.topic == TRUST_TOPIC["left"]:
                trusted["left"][i] = float(d.get("trusted", 1.0)) >= 0.5
            elif channel.topic == TRUST_TOPIC["right"]:
                trusted["right"][i] = float(d.get("trusted", 1.0)) >= 0.5

    if use_trusted:
        for side in ("left", "right"):
            out_hands[side]["valid"] &= trusted[side]

    return {
        "num_frames": n,
        "R_w2c": R_w2c,
        "t_w2c": t_w2c,
        "left": out_hands["left"],
        "right": out_hands["right"],
        "conf_left": conf["left"],
        "conf_right": conf["right"],
        "trusted_left": trusted["left"],
        "trusted_right": trusted["right"],
    }


def _resolve_wrist_R(h: dict[str, Any], mode: str) -> np.ndarray:
    """Wrist rotation (3x3, pelvis frame) for one hand-frame given the mode.

    "recompute": re-derive from joints (unified L/R; falls back to the stored
    quaternion on degenerate keypoints). "stored": use the mcap quaternion.
    """
    if mode == "recompute":
        R = wrist_orientation_R_from_joints(
            h["wrist_pos"], h["thumb_base"], h["middle_base"], h["pinky_base"]
        )
        if R is not None:
            return R
    return quat_xyzw_to_rotmat(h["wrist_quat_xyzw"])


def _parse_trackers(proto: Any, side: str, status_active_cache: dict[str, int]) -> dict[str, Any]:
    """Parse a safari Trackers message into named-keypoint arrays for one hand."""
    by_name: dict[str, Any] = {tk.name: tk for tk in proto.trackers}
    wrist = by_name.get(f"{side}_wrist")
    invalid = {"valid": False}
    if wrist is None:
        return invalid

    # Resolve ACTIVE enum value once (dynamic descriptor).
    if "v" not in status_active_cache:
        try:
            enum_t = wrist.DESCRIPTOR.fields_by_name["status"].enum_type
            status_active_cache["v"] = enum_t.values_by_name["ACTIVE"].number
        except Exception:
            status_active_cache["v"] = -1
    active_val = status_active_cache["v"]

    if active_val >= 0 and getattr(wrist, "status", active_val) != active_val:
        return invalid
    if getattr(wrist.metadata, "is_quality_bad", False):
        return invalid

    def _pos(name: str) -> np.ndarray | None:
        tk = by_name.get(name)
        if tk is None:
            return None
        p = list(tk.pose.position_meters_xyz)
        return np.array(p, dtype=np.float64) if len(p) == 3 else None

    wpos = _pos(f"{side}_wrist")
    wquat = list(wrist.pose.orientation_xyzw)
    if wpos is None or len(wquat) != 4:
        return invalid

    fingertips = np.zeros((5, 3), dtype=np.float64)
    for j, tip in enumerate(FINGERTIP_NAMES):
        pos = _pos(f"{side}_{tip}")
        if pos is None:
            return invalid
        fingertips[j] = pos

    # Base joints for the unified wrist-frame recompute (vendor convention).
    thumb_base = _pos(f"{side}_{WRIST_BASIS_NAMES['thumb']}")
    middle_base = _pos(f"{side}_{WRIST_BASIS_NAMES['middle']}")
    pinky_base = _pos(f"{side}_{WRIST_BASIS_NAMES['pinky']}")
    if thumb_base is None or middle_base is None or pinky_base is None:
        return invalid

    return {
        "valid": True,
        "wrist_pos": wpos,
        "wrist_quat_xyzw": np.array(wquat, dtype=np.float64),
        "fingertips": fingertips,
        "thumb_base": thumb_base,
        "middle_base": middle_base,
        "pinky_base": pinky_base,
    }
