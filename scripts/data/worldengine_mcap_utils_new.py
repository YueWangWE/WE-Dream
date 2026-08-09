#!/usr/bin/env python3
"""Helpers for the **new** WorldEngine (Safari "Ara") mcap delivery format.

This module is additive: everything unchanged between the two deliveries is
re-exported from :mod:`worldengine_mcap_utils`, so the legacy pipeline keeps
running against untouched code. Only the bits that actually changed live here.

What changed between the old ``batch_0605`` delivery and the new one
(verified topic-by-topic on real samples of both):

* **Language annotation moved.** The old delivery carried a single
  whole-episode string in the ``/session`` label ``task_description`` (plus
  ``task_id`` / ``scene_description`` / ``environment_description``). In the new
  delivery those labels are all **empty strings**, and the description is
  published on a new ``/description`` topic (jsonschema, payload
  ``{"text": "..."}``) at **1 Hz** -- i.e. one message per second of video, so a
  3600-frame / 120 s segment carries 120 messages. On the sample all 120 carry
  the same sentence, but the topic is per-second by construction, so this module
  reads *all* of them and reports how many distinct strings an episode has.
* **Filename gained a ``_video`` suffix.** ``<segment_id>_video.mcap`` instead of
  ``<hash>__<segment_id>.mcap``. Since ``episode_uid`` is the filename stem, the
  suffix is stripped so the uid equals the vendor's ``external_session_id``.
* **A ``seg_eval_metrics`` mcap metadata record was added** -- per-segment QC
  numbers (``passed``, ``*_violation_rate``, ``image_blurry_rate``, ...) that can
  be used to drop bad episodes before spending GPU hours on them.
* Topics added: ``/description``, ``/file_metadata``, ``/sync``,
  ``/upperbody/tracking``, ``/hand/tracking/{left,right}``,
  ``/image/camera_raw/down/{lview,rview}/*``,
  ``/scene/optim/result/joint-frames/{l,r}hand``.
* Topics removed: ``/plot/confidence``, ``/scene/head/trajectory``. The keypoint
  annotation topics were renamed ``/image/optim/result/kpts/{lview,rview}/*`` ->
  ``/image/optim/result/kpts/down/{lview,rview}/*``.
* ``/session`` label values now serialize as native JSON types (``true``,
  ``0.0``) rather than always-strings.

What did **not** change (so the latent pipeline needs no other edits):
the video topic ``/image/camera/down/lview/image``, its av1 encoding, the
1280x720 resolution, the rectified pinhole intrinsics (D=0) and the 30 Hz frame
rate are all byte-for-byte equivalent between the two deliveries.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

# Re-export the unchanged constants/helpers so callers only import this module.
from worldengine_mcap_utils import (  # noqa: F401
    CAM_CHILD_FRAME,
    CAM_PARENT_FRAME,
    DEFAULT_VIDEO_TOPIC,
    DOWN_LVIEW_TOPIC,
    DOWN_RVIEW_TOPIC,
    EMBODIMENT,
    HEADCAM_TOPIC,
    INTRINSICS_TOPIC,
    LEFT_HAND_TOPIC,
    RIGHT_HAND_TOPIC,
    SESSION_TOPIC,
    SKELETON_TOPIC,
    TF_TOPIC,
    WRISTPOSE_TOPIC,
    _intrinsics_wh,
    _label_value_str,
    _make_proto_reader,
    read_camera_intrinsics,
    read_video_obus,
)

# ---- New-format topic constants -------------------------------------------
# Per-second task description (jsonschema, payload {"text": "..."}).
DESCRIPTION_TOPIC = "/description"
# Per-segment QC numbers, stored as an mcap *metadata record* (not a topic).
SEG_METRICS_METADATA = "seg_eval_metrics"

# Filename suffixes stripped from the mcap stem to recover the vendor segment id
# (== the /session label ``external_session_id``).
UID_STRIP_SUFFIXES: tuple[str, ...] = ("_video",)

# How to collapse a per-second description track into one episode-level string.
TASK_TEXT_MODES = ("dominant", "first", "longest")


def stable_episode_uid_new(
    mcap_path: str | Path, strip_suffixes: tuple[str, ...] = UID_STRIP_SUFFIXES
) -> str:
    """Episode uid for the new delivery: filename stem minus the ``_video`` suffix.

    Stripping keeps the uid identical to the vendor's ``external_session_id`` /
    ``seg_eval_metrics.data_id``, which makes the index joinable against vendor
    manifests. Pass ``strip_suffixes=()`` to keep the raw stem.
    """
    stem = Path(mcap_path).stem
    for suf in strip_suffixes:
        if suf and stem.endswith(suf):
            return stem[: -len(suf)]
    return stem


def read_task_descriptions(mcap_path: str | Path) -> list[tuple[int, str]]:
    """Read every ``/description`` message as ``(log_time_ns, text)``, time-sorted.

    Returns an empty list when the topic is absent (i.e. an old-format mcap).
    """
    from mcap.reader import make_reader

    out: list[tuple[int, str]] = []
    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        for _schema, _channel, message in reader.iter_messages(topics=[DESCRIPTION_TOPIC]):
            try:
                payload = json.loads(message.data)
            except Exception:  # noqa: BLE001  -- a single corrupt message must not kill the episode
                continue
            text = str(payload.get("text", "") or "").strip()
            if text:
                out.append((int(message.log_time), text))
    out.sort(key=lambda x: x[0])
    return out


def pick_task_text(descriptions: list[tuple[int, str]], mode: str = "dominant") -> str:
    """Collapse a per-second description track into one episode-level string.

    ``dominant`` (default) takes the most frequent text, breaking ties by
    earliest appearance -- the right choice when a segment is mostly one activity
    with a stray differing second at a boundary. ``first`` / ``longest`` are
    escape hatches for datasets that turn out to behave differently.
    """
    if not descriptions:
        return ""
    texts = [t for _, t in descriptions]
    if mode == "first":
        return texts[0]
    if mode == "longest":
        return max(texts, key=len)
    if mode != "dominant":
        raise ValueError(f"unknown task_text mode: {mode!r} (expected one of {TASK_TEXT_MODES})")
    counts = Counter(texts)
    top = max(counts.values())
    for t in texts:  # first text (in time order) that attains the max count
        if counts[t] == top:
            return t
    return texts[0]


def read_seg_eval_metrics(mcap_path: str | Path) -> dict[str, str]:
    """Read the ``seg_eval_metrics`` mcap metadata record (empty dict if absent).

    Values are kept as the raw strings the vendor wrote; callers coerce the few
    fields they care about (see :func:`seg_metrics_ok`).
    """
    from mcap.reader import make_reader

    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        for record in reader.iter_metadata():
            if record.name == SEG_METRICS_METADATA:
                return dict(record.metadata)
    return {}


def seg_metrics_ok(metrics: dict[str, str]) -> bool:
    """Vendor's own verdict for a segment: ``passed == 1``.

    Absent metrics count as OK so that mcaps without the metadata record are
    never silently dropped.
    """
    if not metrics or "passed" not in metrics:
        return True
    try:
        return float(metrics["passed"]) >= 0.5
    except (TypeError, ValueError):
        return True


def read_episode_meta_new(
    mcap_path: str | Path,
    video_topic: str = DEFAULT_VIDEO_TOPIC,
    task_text_mode: str = "dominant",
    strip_suffixes: tuple[str, ...] = UID_STRIP_SUFFIXES,
    read_metrics: bool = True,
) -> dict[str, Any]:
    """Lightweight per-episode metadata for the new delivery (no video decode).

    Same contract as ``worldengine_mcap_utils.read_episode_meta`` -- the record
    is consumed unchanged by ``export_worldengine_videos.py`` and, through the
    mp4 index, by the LAM extractor and the LeRobot converter -- plus the
    new-format extras (``task_text_source``, ``task_text_num_unique``,
    ``task_text_alts``, ``external_session_id``, ``seg_*``).

    ``task_text`` prefers ``/description``; if that topic is missing or empty it
    falls back to the old ``/session`` label, so this one function reads BOTH
    delivery formats.
    """
    from google.protobuf.json_format import MessageToDict

    mcap_path = str(mcap_path)
    intr_topic = INTRINSICS_TOPIC.get(video_topic, "")
    out: dict[str, Any] = {
        "episode_uid": stable_episode_uid_new(mcap_path, strip_suffixes),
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
        "task_text": "",
        "task_id": "",
        "language_code": "",
        "external_session_id": "",
        "task_text_source": "",
        "task_text_num_unique": 0,
        "task_text_alts": [],
        "error": "",
    }

    # Channel message counts + time range come from the summary (cheap: no scan).
    with open(mcap_path, "rb") as f:
        from mcap.reader import make_reader

        reader = make_reader(f)
        summary = reader.get_summary()
        topic_by_cid = {cid: ch.topic for cid, ch in summary.channels.items()}
        counts: dict[str, int] = {}
        if summary.statistics:
            for cid, cnt in summary.statistics.channel_message_counts.items():
                counts[topic_by_cid.get(cid, "")] = cnt
        n_video = int(counts.get(video_topic, 0))
        out["num_frames"] = n_video
        out["has_front_camera"] = n_video > 0
        out["has_left_hand"] = (counts.get(SKELETON_TOPIC["left"], 0) > 0
                                or counts.get(LEFT_HAND_TOPIC, 0) > 0)
        out["has_right_hand"] = (counts.get(SKELETON_TOPIC["right"], 0) > 0
                                 or counts.get(RIGHT_HAND_TOPIC, 0) > 0)
        out["has_description_topic"] = counts.get(DESCRIPTION_TOPIC, 0) > 0
        if summary.statistics and n_video > 1:
            span_s = (summary.statistics.message_end_time
                      - summary.statistics.message_start_time) / 1e9
            if span_s > 0:
                out["fps"] = round((n_video - 1) / span_s, 3)

    # Language: /description (new) with a /session fallback (old).
    descs = read_task_descriptions(mcap_path) if out["has_description_topic"] else []
    if descs:
        uniq = sorted(set(t for _, t in descs))
        out["task_text"] = pick_task_text(descs, task_text_mode)
        out["task_text_source"] = DESCRIPTION_TOPIC
        out["task_text_num_unique"] = len(uniq)
        # Only pay the index-size cost for the (expected-rare) multi-task segments.
        out["task_text_alts"] = [t for t in uniq if t != out["task_text"]] if len(uniq) > 1 else []

    # Intrinsics + session metadata in a single decoded pass.
    want = [t for t in (intr_topic, SESSION_TOPIC) if t]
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
                    out["image_width"], out["image_height"] = _intrinsics_wh(d)
                elif channel.topic == SESSION_TOPIC:
                    for lab in d.get("labels", []):
                        key = lab.get("key")
                        val = _label_value_str(lab.get("label_value", ""))
                        if key == "device_type":
                            out["device_type"] = val
                        elif key == "session_log_type":
                            out["session_log_type"] = val
                        elif key == "task_id":
                            out["task_id"] = val
                        elif key == "language_code":
                            out["language_code"] = val
                        elif key == "external_session_id":
                            out["external_session_id"] = val
                        elif key == "task_description" and not out["task_text"]:
                            if val:
                                out["task_text"] = val
                                out["task_text_source"] = SESSION_TOPIC
                                out["task_text_num_unique"] = 1
                if len(seen) == len(want):
                    break

    if read_metrics:
        metrics = read_seg_eval_metrics(mcap_path)
        out["seg_metrics_present"] = bool(metrics)
        out["seg_passed"] = seg_metrics_ok(metrics)
        for key in ("violation_rate", "untrusted_rate", "image_blurry_rate",
                    "stereo_reproj_error_left_mean"):
            if key in metrics:
                try:
                    out[f"seg_{key}"] = float(metrics[key])
                except (TypeError, ValueError):
                    pass

    return out
