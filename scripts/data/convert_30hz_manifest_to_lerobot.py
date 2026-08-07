#!/usr/bin/env python3
"""Convert 30Hz frame manifest + latent table to LeRobot dataset format.

This script builds one LeRobot episode per source episode_uid.
Each output episode contains:
- video: selected 30Hz frames
- action: latent vectors aligned by (episode_uid, src_frame_idx)
- state: zero vectors (configurable dim)
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("BLOSC_NTHREADS", "2")

import argparse
import ast
import gc
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# pylint: disable=no-member


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert 30Hz manifest+latent to LeRobot dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest", default=None, help="30Hz frame manifest parquet/jsonl.")
    parser.add_argument(
        "--index_jsonl",
        default=None,
        help="EgoDex index JSONL (from index_egodex_dataset.py). "
        "If provided, skips the manifest step and generates frame rows on-the-fly with stride=1.",
    )
    parser.add_argument("--latent_file", required=True, help="Latent file parquet/jsonl/csv/npz.")
    parser.add_argument(
        "--frame_source",
        choices=["mp4", "egoverse_zarr"],
        required=True,
        help="Frame source used by manifest.",
    )
    parser.add_argument("--output_root", required=True, help="Output LeRobot dataset root.")
    parser.add_argument("--fps", type=float, default=30.0, help="Output fps metadata.")
    parser.add_argument("--video_key", default="front", help="Output video key suffix.")
    parser.add_argument("--state_dim", type=int, default=1, help="Zero state vector dimension.")
    parser.add_argument("--chunk_size", type=int, default=1000, help="Episodes per chunk folder.")
    parser.add_argument("--max_episodes", type=int, default=None, help="Debug: cap episodes.")
    parser.add_argument(
        "--manifest_episode_batch",
        type=int,
        default=50,
        help="When max_episodes is unset, stream manifest by this many episodes per batch.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output_root if exists.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume: keep existing output_root and skip episodes whose parquet+video already exist.",
    )
    parser.add_argument(
        "--shard_idx",
        type=int,
        default=0,
        help="Multi-node sharding: this node's shard index (0..num_shards-1).",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Multi-node sharding: total number of shards. Each node processes episodes where global episode_idx %% num_shards == shard_idx.",
    )
    parser.add_argument("--train_ratio", type=float, default=1.0, help="Train split ratio.")
    parser.add_argument("--val_ratio", type=float, default=0.0, help="Val split ratio.")
    parser.add_argument("--test_ratio", type=float, default=0.0, help="Test split ratio.")
    parser.add_argument(
        "--task_text_fallback",
        default="pretrain with latent actions",
        help="Fallback task text.",
    )
    parser.add_argument(
        "--video_mode",
        choices=["symlink", "copy", "reencode"],
        default="symlink",
        help="Video handling: 'symlink' creates symlinks to original MP4s (fast), "
        "'copy' copies the original MP4 file as-is (portable, no re-encoding), "
        "'reencode' decodes and re-encodes frames (slow but works for partial frames or zarr sources).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of parallel workers for video re-encoding. "
        "0 = sequential (default). >0 = multiprocessing with N workers. "
        "Useful for egoverse_zarr where reencode is required.",
    )
    return parser.parse_args()


def _iter_manifest_episode_batches(path: Path, source_col: str, episode_batch_size: int) -> Any:
    """Yield manifest DataFrame batches without splitting episodes."""
    if episode_batch_size <= 0:
        raise ValueError("manifest_episode_batch must be > 0")

    base_cols = ["episode_uid", "src_frame_idx", source_col]
    optional_cols = ["task", "active_prompt", "annotation.task"]

    def _iter_rows():
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            import pyarrow.parquet as pq  # type: ignore

            pf = pq.ParquetFile(path)
            existing = set(pf.schema_arrow.names)
            read_cols = [c for c in base_cols if c in existing] + [c for c in optional_cols if c in existing]
            miss = set(base_cols) - set(read_cols)
            if miss:
                raise KeyError(f"manifest missing required columns: {sorted(miss)}")
            for batch in pf.iter_batches(batch_size=200000, columns=read_cols):
                for row in batch.to_pylist():
                    yield row
            return
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    row = {k: obj.get(k) for k in base_cols if k in obj}
                    for k in optional_cols:
                        if k in obj:
                            row[k] = obj[k]
                    miss = [k for k in base_cols if k not in row]
                    if miss:
                        raise KeyError(f"manifest missing required columns: {sorted(miss)}")
                    yield row
            return
        raise ValueError(f"Unsupported manifest suffix: {suffix}")

    rows: list[dict[str, Any]] = []
    batch_eps: set[str] = set()
    last_ep: str | None = None
    for row in _iter_rows():
        ep = str(row["episode_uid"])
        row["episode_uid"] = ep
        row["src_frame_idx"] = int(row["src_frame_idx"])

        # Keep whole episodes together in a batch.
        if last_ep is not None and ep != last_ep and ep not in batch_eps and len(batch_eps) >= episode_batch_size:
            yield pd.DataFrame(rows)
            rows = []
            batch_eps = set()

        rows.append(row)
        batch_eps.add(ep)
        last_ep = ep

    if rows:
        yield pd.DataFrame(rows)


def _load_manifest_with_episode_cap(path: Path, source_col: str, max_episodes: int) -> pd.DataFrame:
    """Stream manifest and keep only first N episode_uids (low-memory path)."""
    if max_episodes <= 0:
        raise ValueError("max_episodes must be > 0")

    keep_uids: set[str] = set()
    rows: list[dict[str, Any]] = []
    base_cols = ["episode_uid", "src_frame_idx", source_col]
    optional_cols = ["task", "active_prompt", "annotation.task"]
    stopped = False

    def maybe_keep_row(row: dict[str, Any]) -> bool:
        nonlocal stopped
        ep = str(row["episode_uid"])
        if ep in keep_uids:
            return True
        if len(keep_uids) < max_episodes:
            keep_uids.add(ep)
            return True
        # Manifest rows are emitted episode by episode in current pipeline.
        # Once we saw enough episodes and hit a new episode_uid, stop scanning.
        stopped = True
        return False

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq  # type: ignore

        pf = pq.ParquetFile(path)
        existing = set(pf.schema.names)
        read_cols = [c for c in base_cols if c in existing] + [c for c in optional_cols if c in existing]
        miss = set(base_cols) - set(read_cols)
        if miss:
            raise KeyError(f"manifest missing required columns: {sorted(miss)}")

        for batch in pf.iter_batches(batch_size=200000, columns=read_cols):
            batch_rows = batch.to_pylist()
            for r in batch_rows:
                if maybe_keep_row(r):
                    rows.append(r)
                elif stopped:
                    break
            if stopped:
                break
        return pd.DataFrame(rows)

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                row = {k: obj.get(k) for k in base_cols if k in obj}
                for k in optional_cols:
                    if k in obj:
                        row[k] = obj[k]
                miss = [k for k in base_cols if k not in row]
                if miss:
                    raise KeyError(f"manifest missing required columns: {sorted(miss)}")
                if maybe_keep_row(row):
                    rows.append(row)
                elif stopped:
                    break
        return pd.DataFrame(rows)

    raise ValueError(f"Unsupported manifest suffix: {suffix}")


def _parse_latent_cell(v: Any) -> list[float]:
    if isinstance(v, list):
        return [float(x) for x in v]
    if isinstance(v, np.ndarray):
        return [float(x) for x in v.tolist()]
    if isinstance(v, str):
        vv = v.strip()
        if not vv:
            return []
        try:
            arr = json.loads(vv)
        except json.JSONDecodeError:
            arr = ast.literal_eval(vv)
        if not isinstance(arr, list):
            raise ValueError(f"latent cell is not list: {v}")
        return [float(x) for x in arr]
    raise ValueError(f"Unsupported latent cell type: {type(v)}")


def _load_latent_table(path: Path, episode_uids: set[str] | None = None) -> pd.DataFrame:
    latent_candidates = ("latent_action", "hand_action", "latent", "z_rep", "z_mu", "element")
    if path.is_dir():
        return _load_latent_table_from_shards(path, episode_uids, latent_candidates)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        if episode_uids:
            # Stream parquet and keep only selected episode_uids to avoid full-table OOM.
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            pf = pq.ParquetFile(path)
            # Use Arrow schema names (logical/top-level columns). Parquet schema.names
            # may expose nested list leaf names like "element".
            names = set(pf.schema_arrow.names)
            latent_col = next((c for c in latent_candidates if c in names), None)
            if latent_col is None:
                fallback_cols = [c for c in pf.schema_arrow.names if c not in ("episode_uid", "src_frame_idx")]
                if fallback_cols:
                    latent_col = fallback_cols[0]
                    print(
                        f"[WARN] latent column not found in standard names {latent_candidates}; "
                        f"fallback to '{latent_col}'"
                    )
            need = {"episode_uid", "src_frame_idx"}
            if latent_col is None:
                need = {"episode_uid", "src_frame_idx", "latent_action"}
            miss = need - names
            if miss:
                raise KeyError(f"latent table missing columns: {sorted(miss)}")

            import pyarrow.compute as pc  # type: ignore

            ep_buf: list[str] = []
            src_buf: list[int] = []
            lat_buf: list[Any] = []
            keep = set(str(x) for x in episode_uids)
            keep_arr = pa.array(sorted(keep), type=pa.string())
            for rb in pf.iter_batches(
                batch_size=200000, columns=["episode_uid", "src_frame_idx", latent_col]
            ):
                tb = pa.Table.from_batches([rb])
                # Filter at the Arrow level BEFORE materializing. Previously every
                # batch did .to_pylist() on the whole shard's latent column (42M
                # rows x 32 floats) just to keep ~5% -> minutes per batch. Now we
                # only materialize the kept rows.
                tb = tb.filter(pc.is_in(tb.column("episode_uid"), value_set=keep_arr))
                if tb.num_rows == 0:
                    continue
                ep_buf.extend(str(x) for x in tb.column("episode_uid").to_pylist())
                src_buf.extend(int(x) for x in tb.column("src_frame_idx").to_pylist())
                lat_buf.extend(tb.column(latent_col).to_pylist())
            df = pd.DataFrame(
                {
                    "episode_uid": ep_buf,
                    "src_frame_idx": src_buf,
                    "latent_action": lat_buf,
                }
            )
        else:
            df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        df = pd.DataFrame(rows)
    elif suffix == ".npz":
        arr = np.load(path, allow_pickle=True)
        for key in ("episode_uid", "src_frame_idx", "latent_action"):
            if key not in arr:
                raise KeyError(f"npz missing key: {key}")
        lat = np.asarray(arr["latent_action"])
        if lat.ndim != 2:
            raise ValueError(f"npz latent_action must be [N, D], got {lat.shape}")
        df = pd.DataFrame(
            {
                "episode_uid": np.asarray(arr["episode_uid"]).astype(str).tolist(),
                "src_frame_idx": np.asarray(arr["src_frame_idx"]).astype(int).tolist(),
                "latent_action": lat.tolist(),
            }
        )
    else:
        raise ValueError(f"Unsupported latent_file suffix: {suffix}")

    need = {"episode_uid", "src_frame_idx", "latent_action"}
    if "latent_action" not in df.columns:
        alt = next((c for c in latent_candidates if c in df.columns), None)
        if alt is None:
            fallback_cols = [c for c in df.columns if c not in ("episode_uid", "src_frame_idx")]
            if fallback_cols:
                alt = fallback_cols[0]
                print(
                    f"[WARN] latent column not found in standard names {latent_candidates}; "
                    f"fallback to '{alt}'"
                )
        if alt is not None:
            df = df.rename(columns={alt: "latent_action"})
    miss = need - set(df.columns)
    if miss:
        raise KeyError(f"latent table missing columns: {sorted(miss)}")
    df = df.copy()
    df["episode_uid"] = df["episode_uid"].astype(str)
    df["src_frame_idx"] = df["src_frame_idx"].astype(int)
    df["latent_action"] = df["latent_action"].map(_parse_latent_cell)
    if episode_uids:
        df = df[df["episode_uid"].isin(episode_uids)].copy()
    return df


def _stable_shard_id(uid: str, num_shards: int) -> int:
    h = hashlib.md5(uid.encode("utf-8")).hexdigest()
    return int(h, 16) % num_shards


def _load_latent_table_from_shards(
    shard_dir: Path, episode_uids: set[str] | None, latent_candidates: tuple[str, ...]
) -> pd.DataFrame:
    import pyarrow.parquet as pq  # type: ignore

    shard_files = sorted(shard_dir.glob("shard_*.parquet"))
    if not shard_files:
        raise FileNotFoundError(f"No shard_*.parquet found in: {shard_dir}")

    shard_ids = [
        int(p.stem.split("_")[-1])
        for p in shard_files
        if p.stem.startswith("shard_") and p.stem.split("_")[-1].isdigit()
    ]
    if not shard_ids:
        raise RuntimeError(f"No valid shard id found in: {shard_dir}")
    # Keep hash modulus consistent with writer naming (e.g., shard_0000..0063 => mod 64).
    num_shards = max(shard_ids) + 1

    keep_by_sid: dict[int, list[str]] | None = None
    if episode_uids:
        keep_by_sid = {}
        for uid in episode_uids:
            sid = _stable_shard_id(str(uid), num_shards)
            keep_by_sid.setdefault(sid, []).append(str(uid))
        target_ids = set(keep_by_sid.keys())
        use_files = [
            p
            for p in shard_files
            if p.stem.startswith("shard_")
            and p.stem.split("_")[-1].isdigit()
            and int(p.stem.split("_")[-1]) in target_ids
        ]
        if not use_files:
            return pd.DataFrame(columns=["episode_uid", "src_frame_idx", "latent_action"])
    else:
        use_files = shard_files

    dfs: list[pd.DataFrame] = []
    for fp in use_files:
        sid = int(fp.stem.split("_")[-1])
        pf = pq.ParquetFile(fp)
        cols = list(pf.schema_arrow.names)
        latent_col = "latent_action" if "latent_action" in cols else None
        if latent_col is None:
            latent_col = next((c for c in latent_candidates if c in cols), None)
        if latent_col is None:
            fallback_cols = [c for c in cols if c not in ("episode_uid", "src_frame_idx")]
            if fallback_cols:
                latent_col = fallback_cols[0]
        if latent_col is None:
            continue
        need = {"episode_uid", "src_frame_idx", latent_col}
        miss = need - set(cols)
        if miss:
            continue
        read_cols = ["episode_uid", "src_frame_idx", latent_col]
        filters = None
        if keep_by_sid is not None:
            want = keep_by_sid.get(sid, [])
            if not want:
                continue
            filters = [("episode_uid", "in", want)]
        try:
            df = pd.read_parquet(fp, columns=read_cols, filters=filters)
        except TypeError:
            # Some engines may not support filters; fallback to post-filter.
            df = pd.read_parquet(fp, columns=read_cols)
            if keep_by_sid is not None:
                want_set = set(keep_by_sid.get(sid, []))
                if want_set:
                    df = df[df["episode_uid"].astype(str).isin(want_set)].copy()
                else:
                    continue
        if df.empty:
            continue
        if latent_col != "latent_action":
            df = df.rename(columns={latent_col: "latent_action"})
        dfs.append(df.loc[:, ["episode_uid", "src_frame_idx", "latent_action"]].copy())

    if not dfs:
        return pd.DataFrame(columns=["episode_uid", "src_frame_idx", "latent_action"])
    out = pd.concat(dfs, axis=0, ignore_index=True)
    out["episode_uid"] = out["episode_uid"].astype(str)
    out["src_frame_idx"] = out["src_frame_idx"].astype(int)
    out["latent_action"] = out["latent_action"].map(_parse_latent_cell)
    return out


def _pick_task_text(df: pd.DataFrame, fallback: str) -> str:
    for key in ("active_prompt", "annotation.task", "task"):
        if key in df.columns:
            vals = df[key].dropna().astype(str)
            vals = vals[vals.str.strip() != ""]
            if len(vals):
                return str(vals.iloc[0])
    return fallback


def _ndarray_to_bytes(arr: np.ndarray, idx: int) -> bytes:
    if arr.shape == ():
        scalar = arr.item()
        if isinstance(scalar, (bytes, bytearray, memoryview, np.bytes_)):
            return bytes(scalar)
        if isinstance(scalar, np.void):
            return bytes(scalar.tobytes())
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr).reshape(-1).tobytes()
    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(arr.astype(np.uint8, copy=False)).reshape(-1).tobytes()
    if arr.dtype.kind in ("S", "a", "V"):
        return np.ascontiguousarray(arr).reshape(-1).tobytes()
    if arr.dtype == object:
        flat = arr.reshape(-1).tolist()
        chunks: list[bytes] = []
        for x in flat:
            if isinstance(x, (bytes, bytearray, memoryview, np.bytes_)):
                chunks.append(bytes(x))
            elif isinstance(x, np.ndarray):
                chunks.append(_ndarray_to_bytes(x, idx))
            else:
                raise RuntimeError(f"Unexpected object payload at {idx}: {type(x)}")
        return b"".join(chunks)
    raise RuntimeError(f"Unexpected ndarray payload at {idx}: dtype={arr.dtype}, shape={arr.shape}")


def _jpeg_item_to_bgr(item: Any, frame_idx: int) -> np.ndarray:
    if isinstance(item, (bytes, bytearray, memoryview, np.bytes_)):
        jpeg_bytes = bytes(item)
    elif isinstance(item, np.ndarray):
        if item.dtype == object and item.shape == ():
            inner = item.item()
            if isinstance(inner, (bytes, bytearray, memoryview, np.bytes_)):
                jpeg_bytes = bytes(inner)
            elif isinstance(inner, np.ndarray):
                jpeg_bytes = _ndarray_to_bytes(inner, frame_idx)
            else:
                raise RuntimeError(f"Unexpected zarr scalar payload type: {type(inner)}")
        else:
            jpeg_bytes = _ndarray_to_bytes(item, frame_idx)
    else:
        raise RuntimeError(f"Unexpected zarr frame type: {type(item)}")

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Failed to decode frame {frame_idx}")
    return frame


def _item_to_jpeg_bytes(item: Any, frame_idx: int) -> bytes:
    """Extract raw JPEG bytes from a zarr frame item *without* decoding to BGR."""
    if isinstance(item, (bytes, bytearray, memoryview, np.bytes_)):
        return bytes(item)
    if isinstance(item, np.ndarray):
        if item.dtype == object and item.shape == ():
            inner = item.item()
            if isinstance(inner, (bytes, bytearray, memoryview, np.bytes_)):
                return bytes(inner)
            if isinstance(inner, np.ndarray):
                return _ndarray_to_bytes(inner, frame_idx)
            raise RuntimeError(f"Unexpected zarr scalar payload type: {type(inner)}")
        return _ndarray_to_bytes(item, frame_idx)
    raise RuntimeError(f"Unexpected zarr frame type: {type(item)}")


class ZarrFrontReader:
    def __init__(self, episode_dir: str) -> None:
        try:
            import zarr  # type: ignore
        except ImportError as exc:
            raise RuntimeError("zarr is required for egoverse_zarr frame source") from exc
        group = zarr.open_group(episode_dir, mode="r")
        if "images.front_1" not in group:
            raise KeyError(f"{episode_dir} missing images.front_1")
        self.images = group["images.front_1"]
        # Bulk-read all frames in one pass (single Lustre IO instead of per-frame).
        self._all = self.images[:]

    def read_frame(self, frame_idx: int) -> np.ndarray:
        return _jpeg_item_to_bgr(self._all[int(frame_idx)], frame_idx)

    def read_jpeg_bytes(self, frame_idx: int) -> bytes:
        """Return raw JPEG bytes for a frame without decoding."""
        return _item_to_jpeg_bytes(self._all[int(frame_idx)], frame_idx)


def _write_video(frames_bgr: list[np.ndarray], out: Path, fps: float) -> tuple[int, int]:
    if not frames_bgr:
        raise ValueError("No frames to write")
    h, w = frames_bgr[0].shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg_write_h264(frames_bgr, out, fps, h, w)
    return h, w


_FFMPEG_BIN: str | None = None


def _get_ffmpeg_bin() -> str:
    global _FFMPEG_BIN
    if _FFMPEG_BIN is not None:
        return _FFMPEG_BIN
    import shutil
    bin_path = shutil.which("ffmpeg")
    if bin_path is None:
        try:
            import imageio_ffmpeg  # type: ignore
            bin_path = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as e:
            raise RuntimeError(
                "ffmpeg not found in PATH and imageio_ffmpeg unavailable. "
                "Install ffmpeg via conda or pip install imageio-ffmpeg."
            ) from e
    _FFMPEG_BIN = bin_path
    return bin_path


def _ffmpeg_write_h264(frames_bgr: list[np.ndarray], out: Path, fps: float, h: int, w: int) -> None:
    """Encode BGR frames to h264 mp4 via streaming Popen to ffmpeg.

    Streams one frame at a time through stdin (memory-efficient), but uses
    blocking write that always sends a full frame in one syscall, avoiding
    the partial-write issue that triggers "packet corrupt" in imageio-ffmpeg.
    """
    import subprocess
    import threading

    ffmpeg_bin = _get_ffmpeg_bin()
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", f"{fps}",
        "-threads", "2",
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "23",
        # x264 默认 keyint=250。超过约 1.1 万帧的 episode 在这么大的 GOP 下会让
        # decord 随机 seek 时耗尽内部 skip 重试上限，静默返回错帧（训练取帧时命中）。
        "-g", "30",
        "-threads", "2",
        "-f", "mp4",  # explicit output format (needed when filename has .tmp suffix)
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    # Drain stderr in background thread so ffmpeg never blocks on stderr write
    # (otherwise a filled 64KB stderr buffer would deadlock our stdin writes).
    stderr_buf: list[bytes] = []
    def _drain_stderr():
        try:
            while True:
                chunk = proc.stderr.read(4096)
                if not chunk:
                    break
                stderr_buf.append(chunk)
        except Exception:
            pass
    t = threading.Thread(target=_drain_stderr, daemon=True)
    t.start()

    try:
        for fr in frames_bgr:
            if fr.shape[:2] != (h, w):
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        proc.stdin.close()
    except BrokenPipeError as e:
        proc.wait(timeout=10)
        t.join(timeout=5)
        err = b"".join(stderr_buf).decode(errors="replace")[:500]
        raise RuntimeError(f"ffmpeg pipe broke for {out}: {e}\nffmpeg stderr: {err}")
    proc.wait()
    t.join(timeout=5)
    if proc.returncode != 0:
        err = b"".join(stderr_buf).decode(errors="replace")[:500]
        raise RuntimeError(f"ffmpeg failed for {out} (rc={proc.returncode}): {err}")


def _ffmpeg_write_h264_from_jpegs(
    jpeg_list: list[bytes], out: Path, fps: float
) -> tuple[int, int]:
    """Pipe raw JPEG bytes to ffmpeg as MJPEG stream → H264 mp4.

    Bypasses the expensive cv2.imdecode + BGR→RGB + raw-pixel piping path.
    ffmpeg decodes MJPEG internally (hardware-friendly) and writes H264.
    Pipe bandwidth drops from ~920 KB/frame (raw pixels) to ~30-50 KB/frame (JPEG).

    Returns (height, width) probed from the first JPEG.
    """
    import subprocess
    import threading

    if not jpeg_list:
        raise ValueError("No JPEG frames to write")

    first_arr = np.frombuffer(jpeg_list[0], dtype=np.uint8)
    first_frame = cv2.imdecode(first_arr, cv2.IMREAD_COLOR)
    if first_frame is None:
        raise RuntimeError(f"Failed to decode first JPEG for dimension probe: {out}")
    h, w = first_frame.shape[:2]
    del first_frame, first_arr

    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = _get_ffmpeg_bin()
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "mjpeg",
        "-r", f"{fps}",
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "23",
        # 同 _ffmpeg_write_h264：小 GOP 以避免 decord 在超长 episode 上 seek 失败
        "-g", "30",
        "-threads", "2",
        "-f", "mp4",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr_buf: list[bytes] = []

    def _drain_stderr() -> None:
        try:
            while True:
                chunk = proc.stderr.read(4096)
                if not chunk:
                    break
                stderr_buf.append(chunk)
        except Exception:
            pass

    t = threading.Thread(target=_drain_stderr, daemon=True)
    t.start()

    try:
        for jpeg_bytes in jpeg_list:
            proc.stdin.write(jpeg_bytes)
        proc.stdin.close()
    except BrokenPipeError as e:
        proc.wait(timeout=10)
        t.join(timeout=5)
        err = b"".join(stderr_buf).decode(errors="replace")[:500]
        raise RuntimeError(f"ffmpeg pipe broke for {out}: {e}\nffmpeg stderr: {err}")
    proc.wait()
    t.join(timeout=5)
    if proc.returncode != 0:
        err = b"".join(stderr_buf).decode(errors="replace")[:500]
        raise RuntimeError(f"ffmpeg failed for {out} (rc={proc.returncode}): {err}")
    return h, w


def _convert_one_episode(task: dict[str, Any]) -> dict[str, Any]:
    """Worker function: convert a single episode (read frames, encode video, write parquet).

    Designed to be called from multiprocessing.Pool. All arguments packed in a dict
    to support pool.map() easily.
    """
    ep_uid = task["ep_uid"]
    ep_df_dict = task["ep_df_dict"]
    episode_idx = task["episode_idx"]
    global_index_start = task["global_index_start"]
    out_root = Path(task["out_root"])
    source_col = task["source_col"]
    frame_source = task["frame_source"]
    video_mode = task["video_mode"]
    fps = task["fps"]
    video_key = task["video_key"]
    state_dim = task["state_dim"]
    chunk_size = task["chunk_size"]
    task_text = task["task_text"]
    resume = bool(task.get("resume", False))

    ep_df = pd.DataFrame(ep_df_dict)
    ep_df = ep_df.sort_values("src_frame_idx").reset_index(drop=True)
    src_path = str(ep_df[source_col].iloc[0])
    frame_ids = ep_df["src_frame_idx"].astype(int).tolist()
    t = len(ep_df)

    chunk_idx = episode_idx // chunk_size
    parquet_path = out_root / f"data/chunk-{chunk_idx:03d}/episode_{episode_idx:06d}.parquet"
    video_path = (
        out_root
        / f"videos/chunk-{chunk_idx:03d}/observation.images.{video_key}/episode_{episode_idx:06d}.mp4"
    )

    # Resume: skip if both parquet and video already exist.
    if resume and parquet_path.exists() and video_path.exists():
        # Probe video to get image_hw without re-encoding.
        cap = cv2.VideoCapture(str(video_path))
        h_existing = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.isOpened() else 0
        w_existing = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.isOpened() else 0
        cap.release()
        if h_existing > 0 and w_existing > 0:
            return {
                "image_hw": (h_existing, w_existing),
                "num_frames": t,
                "episode_idx": episode_idx,
                "skipped": True,
            }
        # Video exists but unreadable: fall through and re-encode.

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    image_hw: tuple[int, int] | None = None

    if video_mode in ("symlink", "copy") and frame_source == "mp4":
        abs_src = str(Path(src_path).resolve())
        if video_path.exists() or video_path.is_symlink():
            video_path.unlink()
        if video_mode == "symlink":
            video_path.symlink_to(abs_src)
        else:
            shutil.copy2(abs_src, str(video_path))
        cap = cv2.VideoCapture(src_path)
        if cap.isOpened():
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap.release()
            if h > 0 and w > 0:
                image_hw = (h, w)
        else:
            cap.release()
    else:
        if frame_source == "egoverse_zarr":
            # Fast path: pipe raw JPEG bytes directly to ffmpeg (skip decode).
            zr = ZarrFrontReader(src_path)
            jpeg_list: list[bytes] = [
                zr.read_jpeg_bytes(int(fid)) for fid in frame_ids
            ]
            del zr
            if jpeg_list:
                video_tmp = video_path.with_suffix(video_path.suffix + ".tmp")
                if video_tmp.exists():
                    video_tmp.unlink()
                h_w, w_w = _ffmpeg_write_h264_from_jpegs(jpeg_list, video_tmp, fps)
                del jpeg_list
                os.replace(video_tmp, video_path)
                image_hw = (h_w, w_w)
        else:
            frames_bgr: list[np.ndarray] = []
            cap = cv2.VideoCapture(src_path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open mp4: {src_path}")
            try:
                cur_pos = int(frame_ids[0])
                cap.set(cv2.CAP_PROP_POS_FRAMES, cur_pos)
                for fid in frame_ids:
                    if fid < cur_pos:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fid))
                        cur_pos = int(fid)
                    while cur_pos < fid:
                        ok, _ = cap.read()
                        if not ok:
                            raise RuntimeError(f"Failed to skip frame {cur_pos} from {src_path}")
                        cur_pos += 1
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError(f"Failed to decode frame {fid} from {src_path}")
                    frames_bgr.append(frame)
                    cur_pos += 1
            finally:
                cap.release()

            if frames_bgr:
                h_w, w_w = frames_bgr[0].shape[:2]
                video_tmp = video_path.with_suffix(video_path.suffix + ".tmp")
                if video_tmp.exists():
                    video_tmp.unlink()
                _ffmpeg_write_h264(frames_bgr, video_tmp, fps, h_w, w_w)
                os.replace(video_tmp, video_path)
                image_hw = (h_w, w_w)

    # Write parquet atomically: write to .tmp then rename.
    state = np.zeros((t, state_dim), dtype=np.float32)
    action = np.asarray(ep_df["latent_action"].tolist(), dtype=np.float32)
    out_df = pd.DataFrame(
        {
            "observation.state": list(state),
            "action": [x.tolist() for x in action],
            "annotation.task": [task_text] * t,
            "timestamp": (ep_df["src_frame_idx"].to_numpy(dtype=np.float32) / float(fps)),
            "episode_index": np.full(t, episode_idx, dtype=np.int64),
            "frame_index": np.arange(t, dtype=np.int64),
            "index": np.arange(global_index_start, global_index_start + t, dtype=np.int64),
            "task_index": np.full(t, int(task.get("task_index", 0)), dtype=np.int64),
            "source_episode_uid": [str(ep_uid)] * t,
        }
    )
    parquet_tmp = parquet_path.with_suffix(parquet_path.suffix + ".tmp")
    if parquet_tmp.exists():
        parquet_tmp.unlink()
    out_df.to_parquet(parquet_tmp, index=False)
    os.replace(parquet_tmp, parquet_path)

    return {"image_hw": image_hw, "num_frames": t, "episode_idx": episode_idx}


def _build_splits(total_episodes: int, train_ratio: float, val_ratio: float, test_ratio: float) -> dict[str, str]:
    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if np.any(ratios < 0):
        raise ValueError("Split ratios must be non-negative")
    ratios = ratios / max(float(np.sum(ratios)), 1e-12)
    raw = ratios * total_episodes
    counts = np.floor(raw).astype(int)
    remainder = int(total_episodes - int(np.sum(counts)))
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        for i in range(remainder):
            counts[order[i % 3]] += 1
    out: dict[str, str] = {}
    start = 0
    for name, count in zip(("train", "val", "test"), counts):
        end = start + int(count)
        if count > 0:
            out[name] = f"{start}:{end}"
        start = end
    return out


def _build_uid_to_idx_map(index_path: Path, source_col: str) -> dict[str, int]:
    """Pre-compute deterministic episode_idx from index JSONL position.

    This makes episode_idx fully reproducible across runs: any rerun (with or
    without --resume, with any --shard_idx, in any order) assigns the same idx
    to the same ep_uid. Avoids counter-drift bugs that cause duplicate files.
    """
    frame_source_is_mp4 = source_col == "mp4_path"
    uid_to_idx: dict[str, int] = {}
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0 or n < 50:
                continue
            if frame_source_is_mp4 and not rec.get("mp4_exists", False):
                continue
            if not frame_source_is_mp4 and not rec.get("has_front_camera", False):
                continue
            ep_uid = str(rec["episode_uid"])
            if ep_uid not in uid_to_idx:
                uid_to_idx[ep_uid] = len(uid_to_idx)
    return uid_to_idx


def _build_task_to_idx_map(index_path: Path, source_col: str, fallback: str) -> dict[str, int]:
    """Deterministic task_text -> task_index, identical on every node/shard.

    Mirrors _build_uid_to_idx_map's filter+order exactly, and derives each
    episode's task string the same way the manifest builder + _pick_task_text
    do (task_text|active_prompt|task, else fallback). First-encounter order, so
    multi-node runs assign consistent task_index and tasks.jsonl/total_tasks
    are complete regardless of which shard writes them.
    """
    frame_source_is_mp4 = source_col == "mp4_path"
    task_to_idx: dict[str, int] = {}
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0 or n < 50:
                continue
            if frame_source_is_mp4 and not rec.get("mp4_exists", False):
                continue
            if not frame_source_is_mp4 and not rec.get("has_front_camera", False):
                continue
            task = rec.get("task_text", "") or rec.get("active_prompt", "") or rec.get("task", "")
            key = str(task) if str(task).strip() != "" else fallback
            if key not in task_to_idx:
                task_to_idx[key] = len(task_to_idx)
    return task_to_idx


def _iter_index_as_manifest_batches(
    index_path: Path, source_col: str, episode_batch_size: int
) -> Any:
    """Expand index JSONL directly to manifest batches (stride=1, all frames).

    This skips the separate build_egodex/egoverse_5hz_manifest.py step entirely.
    Supports both EgoDex (mp4) and EgoVerse (egoverse_zarr) index formats.
    """
    rows: list[dict[str, Any]] = []
    batch_eps: set[str] = set()
    frame_source_is_mp4 = source_col == "mp4_path"

    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0 or n < 50:
                continue
            if frame_source_is_mp4 and not rec.get("mp4_exists", False):
                continue
            if not frame_source_is_mp4 and not rec.get("has_front_camera", False):
                continue
            ep_uid = str(rec["episode_uid"])
            src_val = rec.get("mp4_path", "") if frame_source_is_mp4 else rec.get("episode_dir", "")
            # Pick task text (EgoDex uses task/active_prompt, EgoVerse uses task_text).
            task = rec.get("task_text", "") or rec.get("active_prompt", "") or rec.get("task", "")

            # Yield batch before starting a new episode if batch is full.
            if ep_uid not in batch_eps and len(batch_eps) >= episode_batch_size and rows:
                yield pd.DataFrame(rows)
                rows = []
                batch_eps = set()

            for fid in range(n):
                rows.append(
                    {
                        "episode_uid": ep_uid,
                        "src_frame_idx": fid,
                        source_col: src_val,
                        "task": task,
                        "active_prompt": task,
                    }
                )
            batch_eps.add(ep_uid)

    if rows:
        yield pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.state_dim <= 0:
        raise ValueError("state_dim must be > 0")

    if args.manifest is None and args.index_jsonl is None:
        raise ValueError("Either --manifest or --index_jsonl must be provided")

    latent_path = Path(args.latent_file)
    if not latent_path.exists():
        raise FileNotFoundError(f"latent_file not found: {latent_path}")

    if args.index_jsonl is not None:
        index_path = Path(args.index_jsonl)
        if not index_path.exists():
            raise FileNotFoundError(f"index_jsonl not found: {index_path}")
    else:
        manifest_path = Path(args.manifest)
        if not manifest_path.exists():
            raise FileNotFoundError(f"manifest not found: {manifest_path}")

    out_root = Path(args.output_root)
    if out_root.exists():
        if args.resume:
            print(f"[resume] keeping existing {out_root}")
            # Clean up orphans: video without parquet OR parquet without video.
            # Use Path.relative_to() to safely extract chunk_dir from full path
            # (avoid str.index() bugs when "data"/"videos" appear in parent dirs).
            videos_root = out_root / "videos"
            data_root = out_root / "data"
            removed_videos = 0
            removed_parquets = 0
            # Orphan videos: video exists but matching parquet missing.
            if videos_root.exists():
                for vp in videos_root.rglob("episode_*.mp4"):
                    # vp relative to videos_root: chunk-XXX/observation.images.<key>/episode_NNNNNN.mp4
                    rel = vp.relative_to(videos_root)
                    if len(rel.parts) < 2:
                        continue
                    chunk_dir = rel.parts[0]  # chunk-XXX
                    ep_name = vp.stem
                    parquet_path = data_root / chunk_dir / f"{ep_name}.parquet"
                    if not parquet_path.exists():
                        try:
                            vp.unlink()
                            removed_videos += 1
                        except FileNotFoundError:
                            pass  # Another node already removed it.
            # Orphan parquets: parquet exists but matching video missing.
            if data_root.exists():
                for pp in data_root.rglob("episode_*.parquet"):
                    # pp relative to data_root: chunk-XXX/episode_NNNNNN.parquet
                    rel = pp.relative_to(data_root)
                    if len(rel.parts) < 2:
                        continue
                    chunk_dir = rel.parts[0]  # chunk-XXX
                    ep_name = pp.stem
                    chunk_video_dir = videos_root / chunk_dir
                    has_video = False
                    if chunk_video_dir.exists():
                        for sub in chunk_video_dir.iterdir():
                            if sub.is_dir() and (sub / f"{ep_name}.mp4").exists():
                                has_video = True
                                break
                    if not has_video:
                        try:
                            pp.unlink()
                            removed_parquets += 1
                        except FileNotFoundError:
                            pass  # Another node already removed it.
            if removed_videos or removed_parquets:
                print(
                    f"[resume] removed {removed_videos} orphan video(s) and "
                    f"{removed_parquets} orphan parquet(s)"
                )
        elif args.overwrite:
            shutil.rmtree(out_root)
        else:
            raise FileExistsError(f"{out_root} exists; pass --overwrite or --resume")
    (out_root / "meta").mkdir(parents=True, exist_ok=True)

    source_col = "mp4_path" if args.frame_source == "mp4" else "episode_dir"
    # Pre-compute deterministic episode_idx map (uid -> idx) from index JSONL.
    # All paths (normal + fast-skip + multi-shard) use this map so episode_idx
    # is fully reproducible across runs and never drifts.
    uid_to_idx: dict[str, int] = {}
    task_to_idx: dict[str, int] = {}
    if args.index_jsonl is not None:
        print("[stage] building deterministic episode_idx map from index JSONL...")
        uid_to_idx = _build_uid_to_idx_map(index_path, source_col)
        print(f"[stage] uid_to_idx map: {len(uid_to_idx)} episodes")
        task_to_idx = _build_task_to_idx_map(index_path, source_col, args.task_text_fallback)
        print(f"[stage] task_to_idx map: {len(task_to_idx)} unique tasks")
    print("[stage] loading manifest...")
    if args.index_jsonl is not None:
        # Fast path: expand index JSONL directly (skip Step 2).
        print(f"[stage] expanding index JSONL directly (stride=1): {index_path}")
        manifest_batches = _iter_index_as_manifest_batches(
            index_path, source_col=source_col, episode_batch_size=int(args.manifest_episode_batch)
        )
    elif args.max_episodes is not None:
        mf_cap = _load_manifest_with_episode_cap(
            manifest_path, source_col=source_col, max_episodes=int(args.max_episodes)
        )
        print(f"[stage] manifest loaded: rows={len(mf_cap)}")
        manifest_batches = [mf_cap]
    else:
        print(
            f"[stage] stream manifest by episode batches: "
            f"manifest_episode_batch={int(args.manifest_episode_batch)}"
        )
        manifest_batches = _iter_manifest_episode_batches(
            manifest_path, source_col=source_col, episode_batch_size=int(args.manifest_episode_batch)
        )

    global_index = 0
    total_frames = 0
    total_episodes = 0
    image_hw: tuple[int, int] | None = None
    latent_dim: int | None = None
    total_manifest_rows = 0
    total_latent_rows = 0
    total_joined_rows = 0
    batch_idx = 0
    processed_idxs: list[int] = []  # idxs actually re-encoded (not resume-skipped)
    # Deterministic global task map (index mode): all nodes/shards share the
    # same task_text -> task_index, so multi-node runs stay consistent and
    # tasks.jsonl/total_tasks are complete no matter which shard writes them.
    # Legacy per-process registry (rebuilt from parquets on resume) is used
    # only in manifest mode where there is no index to derive the map from.
    task_registry: dict[str, int] = dict(task_to_idx)
    if not task_registry and args.resume and (out_root / "data").exists():
        import pyarrow.parquet as _pq  # noqa: PLC0415
        print("[stage] resume: scanning existing parquets to rebuild task_registry...")
        for _pp in sorted((out_root / "data").rglob("episode_*.parquet")):
            try:
                _col = _pq.read_table(_pp, columns=["annotation.task"]).column("annotation.task").to_pylist()
                if _col:
                    _txt = str(_col[0]).strip()
                    if _txt not in task_registry:
                        task_registry[_txt] = len(task_registry)
            except Exception:  # noqa: BLE001
                pass
        print(f"[stage] resume: rebuilt task_registry with {len(task_registry)} unique tasks")

    for mf in manifest_batches:
        if args.max_episodes is not None and total_episodes >= int(args.max_episodes):
            break
        if mf is None or mf.empty:
            batch_idx += 1
            continue

        required = {"episode_uid", "src_frame_idx"}
        miss = required - set(mf.columns)
        if miss:
            raise KeyError(f"manifest missing columns: {sorted(miss)}")
        if source_col not in mf.columns:
            raise KeyError(f"manifest missing {source_col} for frame_source={args.frame_source}")
        mf["episode_uid"] = mf["episode_uid"].astype(str)
        mf["src_frame_idx"] = mf["src_frame_idx"].astype(int)
        mf[source_col] = mf[source_col].astype(str)

        # Multi-node: drop other shards' episodes up front so latent load, join,
        # and conversion all operate on this node's 1/num_shards slice only.
        # episode_idx comes from the deterministic uid_to_idx map, so this is
        # exactly the set this node would convert anyway (no output change).
        if uid_to_idx and int(args.num_shards) > 1:
            _ns, _si = int(args.num_shards), int(args.shard_idx)
            _shard_mask = mf["episode_uid"].map(
                lambda u: (u in uid_to_idx) and (uid_to_idx[u] % _ns == _si)
            )
            mf = mf[_shard_mask].reset_index(drop=True)
            if mf.empty:
                print(f"[stage] batch {batch_idx}: no shard-{_si} episodes, skip")
                batch_idx += 1
                continue

        total_manifest_rows += int(len(mf))

        keep_episode_uids = set(mf["episode_uid"].astype(str).drop_duplicates().tolist())
        print(
            f"[stage] batch {batch_idx}: manifest_rows={len(mf)}, "
            f"episodes={len(keep_episode_uids)}"
        )

        # Fast-skip: if resume mode + all episodes this shard handles already have
        # parquet+video, skip loading latent/join/processing for this batch entirely.
        # Uses precomputed uid_to_idx so episode_idx is fully deterministic.
        if args.resume and uid_to_idx:
            batch_episodes_in_order = mf["episode_uid"].drop_duplicates().tolist()
            this_shard_tasks_needed = 0
            this_shard_tasks_skipped = 0
            for ep_uid in batch_episodes_in_order:
                if ep_uid not in uid_to_idx:
                    continue
                ep_idx = uid_to_idx[ep_uid]
                if (ep_idx % int(args.num_shards)) != int(args.shard_idx):
                    continue
                chunk_idx = ep_idx // int(args.chunk_size)
                parquet_p = out_root / f"data/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.parquet"
                video_p = (
                    out_root
                    / f"videos/chunk-{chunk_idx:03d}/observation.images.{args.video_key}/episode_{ep_idx:06d}.mp4"
                )
                if parquet_p.exists() and video_p.exists():
                    this_shard_tasks_skipped += 1
                else:
                    this_shard_tasks_needed += 1
                    break
            if this_shard_tasks_needed == 0:
                print(
                    f"[stage] batch {batch_idx}: fast-skip (all {this_shard_tasks_skipped} "
                    f"shard-{args.shard_idx} episodes already done)"
                )
                # Counters for stats only (idx is now deterministic from uid_to_idx).
                for _, ep_df in mf.groupby("episode_uid", sort=False):
                    total_episodes += 1
                    total_frames += len(ep_df)
                    global_index += len(ep_df)
                batch_idx += 1
                continue

        print(f"[stage] batch {batch_idx}: loading latent table...")
        lt = _load_latent_table(latent_path, episode_uids=keep_episode_uids)
        print(f"[stage] batch {batch_idx}: latent loaded rows={len(lt)}")
        total_latent_rows += int(len(lt))

        print(f"[stage] batch {batch_idx}: joining manifest and latent...")
        merged = mf.merge(lt, on=["episode_uid", "src_frame_idx"], how="inner")
        if merged.empty:
            print(f"[stage] batch {batch_idx}: join empty, skip")
            batch_idx += 1
            continue
        merged = merged.sort_values(["episode_uid", "src_frame_idx"]).reset_index(drop=True)
        print(f"[stage] batch {batch_idx}: join done rows={len(merged)}")
        total_joined_rows += int(len(merged))

        if latent_dim is None:
            latent_dim = int(len(merged.iloc[0]["latent_action"]))
            if latent_dim <= 0:
                raise RuntimeError("latent dimension is zero")

        # Build task list for this batch.
        tasks_for_batch: list[dict[str, Any]] = []
        num_groups = int(merged["episode_uid"].nunique())
        for ep_uid, ep_df in merged.groupby("episode_uid", sort=True):
            if args.max_episodes is not None and total_episodes >= int(args.max_episodes):
                break
            ep_df = ep_df.sort_values("src_frame_idx").reset_index(drop=True)
            if ep_df.empty:
                continue
            t = len(ep_df)
            # Use deterministic episode_idx from precomputed map (independent of
            # processing order, fast-skip, dropped episodes, etc.).
            ep_uid_str = str(ep_uid)
            if uid_to_idx and ep_uid_str in uid_to_idx:
                ep_idx_assigned = uid_to_idx[ep_uid_str]
            else:
                ep_idx_assigned = total_episodes  # fallback for non-index_jsonl mode
            # Multi-node sharding: only this shard handles episodes whose
            # deterministic episode_idx matches.
            this_shard = (ep_idx_assigned % int(args.num_shards)) == int(args.shard_idx)
            if this_shard:
                tasks_for_batch.append(
                    {
                        "ep_uid": ep_uid_str,
                        "ep_df_dict": ep_df.to_dict(orient="list"),
                        "episode_idx": ep_idx_assigned,
                        "global_index_start": global_index,
                        "out_root": str(out_root),
                        "source_col": source_col,
                        "frame_source": args.frame_source,
                        "video_mode": args.video_mode,
                        "fps": float(args.fps),
                        "video_key": args.video_key,
                        "state_dim": int(args.state_dim),
                        "chunk_size": int(args.chunk_size),
                        "task_text": (_ep_task_text := _pick_task_text(ep_df, args.task_text_fallback)),
                        "task_index": task_registry.setdefault(_ep_task_text, len(task_registry)),
                        "resume": bool(args.resume),
                    }
                )
            total_episodes += 1
            total_frames += t
            global_index += t

        if not tasks_for_batch:
            batch_idx += 1
            continue

        # Dispatch: parallel or sequential.
        use_mp = int(args.num_workers) > 0 and len(tasks_for_batch) > 1
        if use_mp:
            import multiprocessing as mp

            pool_size = min(int(args.num_workers), len(tasks_for_batch))
            print(
                f"[stage] batch {batch_idx}: parallel converting {len(tasks_for_batch)} episodes "
                f"with {pool_size} workers"
            )
            import time as _time
            with mp.Pool(pool_size) as pool:
                done = 0
                total = len(tasks_for_batch)
                t0 = _time.time()
                for result in pool.imap_unordered(_convert_one_episode, tasks_for_batch):
                    done += 1
                    if image_hw is None and result["image_hw"] is not None:
                        image_hw = tuple(result["image_hw"])
                    # Track which idxs were ACTUALLY processed (not resume-skipped).
                    if not result.get("skipped", False):
                        processed_idxs.append(int(result["episode_idx"]))
                    elapsed = _time.time() - t0
                    rate = done / elapsed if elapsed > 0 else 0.0
                    eta = (total - done) / rate if rate > 0 else -1
                    print(
                        f"[progress] batch {batch_idx}: {done}/{total} "
                        f"({rate:.2f} ep/s, eta {eta/60:.1f}min) "
                        f"last_idx={result['episode_idx']} "
                        f"{'(skip)' if result.get('skipped') else '(new)'}",
                        flush=True,
                    )
        else:
            import time as _time
            t0 = _time.time()
            for i, task_item in enumerate(tasks_for_batch, start=1):
                result = _convert_one_episode(task_item)
                if image_hw is None and result["image_hw"] is not None:
                    image_hw = tuple(result["image_hw"])
                if not result.get("skipped", False):
                    processed_idxs.append(int(result["episode_idx"]))
                elapsed = _time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0.0
                print(
                    f"[progress] batch {batch_idx}: {i}/{len(tasks_for_batch)} "
                    f"({rate:.2f} ep/s) "
                    f"last_idx={result['episode_idx']} "
                    f"{'(skip)' if result.get('skipped') else '(new)'}",
                    flush=True,
                )

        batch_idx += 1

    # In multi-shard mode, non-zero shards don't write info.json (shard 0 does).
    # They also tolerate empty batches if all their episodes were already done (resume).
    is_primary_shard = int(args.shard_idx) == 0
    if image_hw is None:
        if not is_primary_shard:
            print(f"[shard {args.shard_idx}] no episodes converted (all skipped via resume). Done.")
            return
        raise RuntimeError("No episodes converted")
    if latent_dim is None:
        if not is_primary_shard:
            print(f"[shard {args.shard_idx}] no latent processed. Done.")
            return
        raise RuntimeError("No latent action converted")

    if not is_primary_shard:
        print(
            f"[shard {args.shard_idx}] done. "
            f"Processed {total_episodes} episodes, {total_frames} frames. "
            f"Info.json will be written by shard 0."
        )
        return

    info = {
        "codebase_version": "v2.0",
        "robot_type": "dream",
        "total_episodes": int(total_episodes),
        "total_frames": int(total_frames),
        "total_tasks": max(1, len(task_registry)),
        "fps": float(args.fps),
        "splits": _build_splits(total_episodes, args.train_ratio, args.val_ratio, args.test_ratio),
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "chunks_size": int(args.chunk_size),
        "features": {
            f"observation.images.{args.video_key}": {
                "dtype": "video",
                "shape": [int(image_hw[0]), int(image_hw[1]), 3],
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": float(args.fps),
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            },
            "observation.state": {"dtype": "float32", "shape": [int(args.state_dim)], "names": None},
            "action": {"dtype": "float32", "shape": [int(latent_dim)], "names": None},
            "annotation.task": {"dtype": "string", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        },
    }
    with (out_root / "meta" / "info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    tasks_jsonl = out_root / "meta" / "tasks.jsonl"
    with tasks_jsonl.open("w", encoding="utf-8") as f:
        for task_text, task_idx in sorted(task_registry.items(), key=lambda x: x[1]):
            f.write(json.dumps({"task_index": task_idx, "task": task_text}, ensure_ascii=False) + "\n")
    print(f"  tasks.jsonl: {len(task_registry)} unique tasks -> {tasks_jsonl}")

    print("[convert_30hz_manifest_to_lerobot] done")
    print(f"  manifest_rows: {total_manifest_rows}")
    print(f"  latent_rows: {total_latent_rows}")
    print(f"  joined_rows: {total_joined_rows}")
    print(f"  total_episodes: {total_episodes}")
    print(f"  total_frames: {total_frames}")
    print(f"  latent_dim: {int(latent_dim) if latent_dim is not None else -1}")
    print(f"  output_root: {out_root}")
    print(f"  newly_processed: {len(processed_idxs)} (resume-skipped {total_episodes - len(processed_idxs)})")
    if processed_idxs:
        sorted_idxs = sorted(processed_idxs)
        sample = sorted_idxs[:10] + (['...'] if len(sorted_idxs) > 20 else []) + sorted_idxs[-10:]
        print(f"  processed idxs (sample): {sample}")
        # Save full list to file
        idx_log = out_root / "meta" / "newly_processed_idxs.txt"
        with idx_log.open("w") as f:
            for i in sorted_idxs:
                f.write(f"{i}\n")
        print(f"  full list: {idx_log}")


if __name__ == "__main__":
    main()

