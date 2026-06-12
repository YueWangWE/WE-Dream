#!/usr/bin/env python3
"""Shared helpers for the WorldEngine (Safari "Ara") mcap pipeline.

The WorldEngine human-demo capture stores everything as protobuf/jsonschema
messages inside a single ``*.mcap`` file per recording segment. One mcap file ==
one episode. All topics are frame-locked at 30 Hz with identical ``log_time``s,
so frames align by index after sorting on ``log_time``.

Key topics (see ``Full_Human_demo.json`` layout for the full list):

| topic                                | schema / enc            | meaning                              |
|--------------------------------------|-------------------------|--------------------------------------|
| ``/headcam_original/image``          | foxglove.CompressedVideo (av1) | forward egocentric RGB (1920x1080) |
| ``/image/camera/down/{l,r}view/image`` | foxglove.CompressedVideo (av1) | downward stereo cams (1280x720)   |
| ``/hand/tracking/{left,right}``      | safari_sdk ... Trackers | 21 named 3D hand keypoints (pelvis)  |
| ``/scene/head/pose``                 | foxglove.PoseInFrame    | head / slam camera pose (in pelvis)  |
| ``/scene/slam/camera_pose``          | foxglove.PoseInFrame    | == head pose                         |
| ``/plot/confidence``                 | jsonschema              | per-hand triangulation confidence    |
| ``/session``                         | safari_sdk Session      | device / capture metadata            |

All hand keypoints and poses live in the **pelvis** frame. To match the
EgoDex/EgoVerse 48-D convention we transform them to the **head/camera frame**
using ``/scene/head/pose`` (pelvis acts as the "world" frame here).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# ---- Topic constants -------------------------------------------------------
DEFAULT_VIDEO_TOPIC = "/headcam_original/image"
DOWN_LVIEW_TOPIC = "/image/camera/down/lview/image"
DOWN_RVIEW_TOPIC = "/image/camera/down/rview/image"
HEAD_POSE_TOPIC = "/scene/head/pose"
CAMERA_POSE_TOPIC = "/scene/slam/camera_pose"
LEFT_HAND_TOPIC = "/hand/tracking/left"
RIGHT_HAND_TOPIC = "/hand/tracking/right"
CONFIDENCE_TOPIC = "/plot/confidence"
SESSION_TOPIC = "/session"

# Intrinsics topic per video topic (foxglove.CameraCalibration / SensorCalibration).
INTRINSICS_TOPIC = {
    DEFAULT_VIDEO_TOPIC: "/headcam_original/intrinsics",
    DOWN_LVIEW_TOPIC: "/image/camera/down/lview/intrinsics",
    DOWN_RVIEW_TOPIC: "/image/camera/down/rview/intrinsics",
}

# 21 named keypoints per hand (MediaPipe / MANO ordering). The wrist additionally
# carries an orientation quaternion (xyzw). Fingertips are *_tip.
FINGERTIP_NAMES = ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]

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
) -> dict[str, Any] | None:
    """Decode one mcap into per-frame hand-tracking arrays (pelvis frame).

    Frames are defined by the ``video_topic`` timeline (sorted log_time). All
    frame-locked topics share identical log_times, so each frame's head pose and
    hand keypoints are looked up by exact log_time.

    Returns a dict of numpy arrays, or None if required topics are missing:
      - num_frames: int
      - head_R_w2h (N,3,3), head_t_w2h (N,3): pelvis(world)->head transform
      - left/right: wrist_pos (N,3), wrist_quat_xyzw (N,4), fingertips (N,5,3),
        valid (N,) bool
      - conf_left (N,), conf_right (N,)
    """
    import json as _json

    video_times: list[int] = []
    head: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    hands: dict[str, dict[int, dict[str, Any]]] = {"left": {}, "right": {}}

    proto_topics = [video_topic, HEAD_POSE_TOPIC, LEFT_HAND_TOPIC, RIGHT_HAND_TOPIC]
    status_active_val: dict[str, int] = {}

    with open(mcap_path, "rb") as f:
        reader = _make_proto_reader(f)
        for _schema, channel, message, proto in reader.iter_decoded_messages(topics=proto_topics):
            lt = message.log_time
            topic = channel.topic
            if topic == video_topic:
                video_times.append(lt)
            elif topic == HEAD_POSE_TOPIC:
                p = proto.pose.position
                o = proto.pose.orientation
                head[lt] = (
                    np.array([p.x, p.y, p.z], dtype=np.float64),
                    np.array([o.x, o.y, o.z, o.w], dtype=np.float64),
                )
            elif topic in (LEFT_HAND_TOPIC, RIGHT_HAND_TOPIC):
                side = "left" if topic == LEFT_HAND_TOPIC else "right"
                hands[side][lt] = _parse_trackers(proto, side, status_active_val)

    if not video_times:
        return None
    if not head:
        return None

    video_times.sort()
    n = len(video_times)

    head_R_w2h = np.tile(np.eye(3, dtype=np.float64), (n, 1, 1))
    head_t_w2h = np.zeros((n, 3), dtype=np.float64)
    out_hands: dict[str, dict[str, np.ndarray]] = {}
    for side in ("left", "right"):
        out_hands[side] = {
            "wrist_pos": np.zeros((n, 3), dtype=np.float64),
            "wrist_quat_xyzw": np.tile(np.array([0, 0, 0, 1.0]), (n, 1)),
            "fingertips": np.zeros((n, 5, 3), dtype=np.float64),
            "valid": np.zeros((n,), dtype=bool),
        }

    for i, lt in enumerate(video_times):
        hp = head.get(lt)
        if hp is not None:
            t_h2w, q_h2w = hp
            R_h2w = quat_xyzw_to_rotmat(q_h2w)
            R_w2h = R_h2w.T
            head_R_w2h[i] = R_w2h
            head_t_w2h[i] = -R_w2h @ t_h2w
        for side in ("left", "right"):
            h = hands[side].get(lt)
            if h is None or not h["valid"]:
                continue
            out_hands[side]["wrist_pos"][i] = h["wrist_pos"]
            out_hands[side]["wrist_quat_xyzw"][i] = h["wrist_quat_xyzw"]
            out_hands[side]["fingertips"][i] = h["fingertips"]
            out_hands[side]["valid"][i] = True

    # Confidence (jsonschema topic, decode raw).
    conf = {"left": np.ones((n,), dtype=np.float64), "right": np.ones((n,), dtype=np.float64)}
    time_to_idx = {lt: i for i, lt in enumerate(video_times)}
    with open(mcap_path, "rb") as f:
        from mcap.reader import make_reader
        reader = make_reader(f)
        for _schema, channel, message in reader.iter_messages(topics=[CONFIDENCE_TOPIC]):
            i = time_to_idx.get(message.log_time)
            if i is None:
                continue
            try:
                d = _json.loads(message.data)
            except Exception:
                continue
            if "left" in d:
                conf["left"][i] = float(d["left"])
            if "right" in d:
                conf["right"][i] = float(d["right"])

    return {
        "num_frames": n,
        "head_R_w2h": head_R_w2h,
        "head_t_w2h": head_t_w2h,
        "left": out_hands["left"],
        "right": out_hands["right"],
        "conf_left": conf["left"],
        "conf_right": conf["right"],
    }


def _parse_trackers(proto: Any, side: str, status_active_cache: dict[str, int]) -> dict[str, Any]:
    """Parse a safari Trackers message into named-keypoint arrays for one hand."""
    by_name: dict[str, Any] = {tk.name: tk for tk in proto.trackers}
    wrist_name = f"{side}_wrist"
    wrist = by_name.get(wrist_name)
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

    wpos = list(wrist.pose.position_meters_xyz)
    wquat = list(wrist.pose.orientation_xyzw)
    if len(wpos) != 3 or len(wquat) != 4:
        return invalid

    fingertips = np.zeros((5, 3), dtype=np.float64)
    for j, tip in enumerate(FINGERTIP_NAMES):
        tk = by_name.get(f"{side}_{tip}")
        if tk is None:
            return invalid
        pos = list(tk.pose.position_meters_xyz)
        if len(pos) != 3:
            return invalid
        fingertips[j] = pos

    return {
        "valid": True,
        "wrist_pos": np.array(wpos, dtype=np.float64),
        "wrist_quat_xyzw": np.array(wquat, dtype=np.float64),
        "fingertips": fingertips,
    }
