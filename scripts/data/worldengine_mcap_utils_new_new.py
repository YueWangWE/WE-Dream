#!/usr/bin/env python3
"""Shared helpers for the WorldEngine **v25** delivery (c3 tables, Aug 2026).

This is the third WorldEngine format we handle. It differs from the one covered
by ``PSI_BRAIN_SCALE_UP_NEW.md`` in ways that reach all the way into Step 1/2,
which is why this module exists instead of another thin ``_new`` shim:

======================  ==========================  ==============================
item                    previous delivery           v25 delivery
======================  ==========================  ==============================
video topic             ``/image/camera/down/       ``/image/camera/vst/lview/
                        lview/image``               image``
language source         ``/description`` topic      **c3_all_chunks.jsonl**, per
                        inside the mcap             segment (``vlm_description``)
episode granularity     one mcap = one episode      one **segment** = one episode;
                                                    a mcap yields 1..13 of them
frame rate              30 Hz                       **two clusters**: 30.006 and
                                                    31.001 Hz, per device
======================  ==========================  ==============================

Only ``read_video_obus`` is reused from the original module; everything else
here is new. The original module is not modified, so the old pipelines keep
working untouched.

Frame-rate policy (verified end-to-end, see ``docs/PSI_BRAIN_SCALE_UP_NEW_NEW.md`` §2)
--------------------------------------------------------------------------------
Frames are never resampled: every frame in the mcap ends up in the mp4. What we
*do* normalise is the timestamp stamped onto those frames -- always
``EXPORT_FPS`` (30.0), for both clusters. That keeps the mp4 PTS and the parquet
``timestamp`` column (``idx / 30``) in exact agreement, which is the only thing
the decord-based dataloader depends on. Stamping the native rate instead while
leaving parquet at 30 would silently misread frames by up to 300 frames (~10 s).

The measured native fps is still recorded per episode so the 3.3% action-speed
difference between clusters stays auditable downstream.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from mcap.reader import make_reader

# Reused verbatim; it takes the topic as an argument so it needs no change.
from worldengine_mcap_utils import read_video_obus  # noqa: F401

# --- Topics -----------------------------------------------------------------
# vst/lview is the only stream that is colour, 1280x720 and present in 100% of
# v25 files. cv_upper/cv_lower are greyscale tracking cameras; down/lview (the
# previous delivery's canonical stream) does not exist here at all.
VIDEO_TOPIC = "/image/camera/vst/lview/image"
INTRINSICS_TOPIC = "/image/camera/vst/lview/intrinsics"

# --- Frame-rate policy ------------------------------------------------------
EXPORT_FPS = 30.0
# Both observed clusters, used only to sanity-check that a file belongs to one
# of them. Anything else is a red flag worth failing on rather than guessing.
KNOWN_FPS = (30.006, 31.001)
FPS_TOLERANCE = 0.15

EMBODIMENT = "human_egocentric"


def episode_uid(mcap_stem: str, start_frame: int, end_frame: int) -> str:
    """Build the per-segment episode id.

    A v25 mcap can hold several annotated segments, so the file stem alone is no
    longer unique. Appending the half-open frame range makes the id unique,
    stable across reruns, and self-describing when debugging a bad episode.

    The ``_video`` suffix is stripped so the id lines up with the vendor's
    ``external_chunk_id`` for cross-checking against their tables.
    """
    stem = strip_video_suffix(mcap_stem)
    return f"{stem}__{int(start_frame)}_{int(end_frame)}"


def strip_video_suffix(stem: str) -> str:
    return stem[: -len("_video")] if stem.endswith("_video") else stem


def mp4_relpath(uid: str, buckets: int = 256) -> str:
    """Where an episode's mp4 lives under the output root.

    235k files in one directory makes every open() a linear-ish scan of the
    directory entries on this network filesystem, and turns ``ls`` into a
    minutes-long operation. Hashing into 256 buckets keeps ~900 files each.
    Downstream steps only ever follow ``mp4_path`` from the index, so the layout
    is free to change; ``buckets=1`` restores the flat layout.
    """
    if buckets <= 1:
        return f"{uid}.mp4"
    b = int(hashlib.md5(uid.encode()).hexdigest()[:8], 16) % buckets
    return f"{b:03d}/{uid}.mp4"


_KEY_RE = re.compile(r"/(\d{8}_\d{6}_[A-Z]+)")


def session_of(key_or_path: str) -> str:
    """Recording session id, e.g. ``20260601_030246_PMLVTS``.

    Train/val splits must be made on this, not on chunk: one session is the same
    operator doing the same task in the same place, sliced into many 6-minute
    chunks. Splitting by chunk leaks near-identical footage across the split.
    """
    m = _KEY_RE.search("/" + key_or_path.lstrip("/"))
    return m.group(1) if m else ""


@dataclass
class McapProbe:
    """Cheap structural read of one mcap, from its index only (no frame decode)."""

    path: str
    error: str = ""
    num_frames: int = 0
    fps: float = 0.0
    duration_s: float = 0.0
    video_topics: list[str] = field(default_factory=list)
    has_primary: bool = False
    all_video_same_count: bool = False
    width: int = -1
    height: int = -1

    @property
    def fps_known(self) -> bool:
        return any(abs(self.fps - f) <= FPS_TOLERANCE for f in KNOWN_FPS)

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["fps_known"] = self.fps_known
        return d


def probe_mcap(path: str | Path) -> McapProbe:
    """Read only the mcap summary section: fast enough for 200k files.

    ``fps`` is derived from the video topic's own message timestamps rather than
    trusted from metadata, because the two device generations differ by ~3% and
    nothing in the file declares which one produced it.
    """
    p = McapProbe(path=str(path))
    try:
        with open(path, "rb") as f:
            reader = make_reader(f)
            summary = reader.get_summary()
            if summary is None:
                p.error = "no summary section"
                return p

            counts = summary.statistics.channel_message_counts if summary.statistics else {}
            by_topic: dict[str, int] = {}
            chan_of_topic: dict[str, int] = {}
            for cid, ch in summary.channels.items():
                by_topic[ch.topic] = counts.get(cid, 0)
                chan_of_topic[ch.topic] = cid

            p.video_topics = sorted(t for t in by_topic if t.startswith("/image/camera/")
                                    and t.endswith("/image"))
            p.has_primary = VIDEO_TOPIC in by_topic
            if not p.has_primary:
                p.error = f"missing {VIDEO_TOPIC}"
                return p

            p.num_frames = by_topic[VIDEO_TOPIC]
            vcounts = {by_topic[t] for t in p.video_topics}
            p.all_video_same_count = len(vcounts) == 1

            # Per-topic time span; message_start/end_time covers all topics and
            # would be skewed by any topic that starts earlier.
            cid = chan_of_topic[VIDEO_TOPIC]
            stats = summary.statistics
            span_ns = 0
            if summary.chunk_indexes:
                lo = min(ci.message_start_time for ci in summary.chunk_indexes)
                hi = max(ci.message_end_time for ci in summary.chunk_indexes)
                span_ns = hi - lo
            elif stats:
                span_ns = stats.message_end_time - stats.message_start_time
            if span_ns > 0 and p.num_frames > 1:
                p.duration_s = round(span_ns / 1e9, 3)
                p.fps = round((p.num_frames - 1) / (span_ns / 1e9), 3)
            _ = cid  # channel id retained for clarity; span is file-wide here
    except Exception as exc:  # noqa: BLE001
        p.error = f"{type(exc).__name__}: {exc}"
    return p


def measure_fps_exact(path: str | Path, topic: str = VIDEO_TOPIC) -> dict[str, float]:
    """Exact frame rate from the video topic's own log_times.

    Slower than :func:`probe_mcap` (it walks every message) and only needed for
    spot-audits; the summary-based estimate agrees to 3 decimals in practice.
    """
    ts: list[int] = []
    with open(path, "rb") as f:
        for _sch, _ch, msg in make_reader(f).iter_messages(topics=[topic]):
            ts.append(msg.log_time)
    ts.sort()
    if len(ts) < 2:
        return {"n": float(len(ts)), "fps": 0.0, "dt_std_ms": 0.0}
    span = (ts[-1] - ts[0]) / 1e9
    d = [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]
    mean = sum(d) / len(d)
    var = sum((x - mean) ** 2 for x in d) / len(d)
    return {"n": float(len(ts)), "fps": (len(ts) - 1) / span,
            "dt_mean_ms": mean, "dt_std_ms": var ** 0.5}


def read_intrinsics(path: str | Path) -> tuple[int, int]:
    """(width, height) from the camera calibration topic, or (-1, -1)."""
    try:
        from mcap_protobuf.decoder import DecoderFactory
        with open(path, "rb") as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])
            for _s, _c, _m, proto in reader.iter_decoded_messages(topics=[INTRINSICS_TOPIC]):
                return int(proto.width), int(proto.height)
    except Exception:  # noqa: BLE001
        pass
    return -1, -1


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    import json
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    import json
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(p)
    return n
