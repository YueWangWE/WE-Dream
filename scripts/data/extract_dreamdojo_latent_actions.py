#!/usr/bin/env python3
"""Extract latent actions with DreamDojo LAM from EgoDex frame manifest.

This script reads the 5Hz frame manifest (produced by build_egodex_5hz_manifest.py),
loads a DreamDojo LAM checkpoint, and writes latent actions keyed by:
  - episode_uid
  - src_frame_idx

Output can be consumed by join_latent_actions_to_manifest.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract DreamDojo latent actions from frame manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Frame manifest parquet/jsonl path. Either this or --index_jsonl is required.",
    )
    parser.add_argument(
        "--index_jsonl",
        default=None,
        help="EgoDex index JSONL (from index_egodex_dataset.py). "
        "If provided, skips the manifest step and generates frame rows on-the-fly with stride=1.",
    )
    parser.add_argument(
        "--lam_root",
        default="./external/lam_project",
        help="LAM project root (contains lam/model.py).",
    )
    parser.add_argument("--lam_ckpt", required=True, help="LAM checkpoint path (.ckpt).")
    parser.add_argument("--device", default="cuda:0", help="Torch device, e.g. cuda:0 or cpu.")
    parser.add_argument("--batch_size", type=int, default=64, help="Inference batch size.")
    parser.add_argument(
        "--output_parquet",
        default="data/egodex/manifests/dreamdojo_latent_actions.parquet",
        help="Output latent action parquet.",
    )
    parser.add_argument(
        "--output_npz",
        default=None,
        help="Optional output npz (off by default; pass a path to enable).",
    )
    parser.add_argument(
        "--boundary_mode",
        choices=["drop", "repeat_last"],
        default="drop",
        help="How to handle rows whose next frame is out of range.",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Debug option: process at most N manifest rows.",
    )
    parser.add_argument(
        "--save_jsonl",
        default=None,
        help="Optional output JSONL (off by default; pass a path to enable).",
    )
    parser.add_argument(
        "--frame_source",
        choices=["mp4", "egoverse_zarr"],
        default="mp4",
        help="Frame source type used by manifest.",
    )
    parser.add_argument(
        "--latent_key",
        choices=["z_rep", "z_mu"],
        default="z_rep",
        help="Which LAM output key to use as latent_action.",
    )
    parser.add_argument(
        "--shard_idx",
        type=int,
        default=None,
        help="If set, only process episodes whose hash %% num_shards == shard_idx. "
        "Use with --num_shards for multi-GPU parallel extraction.",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Total number of shards for parallel extraction.",
    )
    parser.add_argument(
        "--episode_list",
        default=None,
        help="Path to a text file with episode_uids (one per line). If set, only "
        "these episodes are processed; --shard_idx/--num_shards are ignored for "
        "filtering. Used by redistribute_lam_remaining.py to rebalance stragglers.",
    )
    parser.add_argument(
        "--parquet_chunk_rows",
        type=int,
        default=50000,
        help="Rows per streaming parquet write chunk.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output parquet. "
        "Skips episodes already present in the output file.",
    )
    parser.add_argument(
        "--drop_corrupt_parts",
        action="store_true",
        help="Delete unreadable part files instead of refusing to merge. A part is "
        "written whole after each episode, so a truncated one can only come from "
        "the process being killed mid-write, and --resume already redid that "
        "episode into a later part. Safe once a full resume pass has completed.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Override stride for frame pairs. Default: use stride from manifest. "
        "With --index_jsonl, default is 1. Set to 6 for 5Hz extraction from 30Hz video.",
    )
    parser.add_argument(
        "--min_frames",
        type=int,
        default=50,
        help="Skip episodes with fewer than this many frames.",
    )
    parser.add_argument(
        "--prefetch_workers",
        type=int,
        default=2,
        help="Number of threads for frame prefetch/preprocess (overlaps with GPU inference).",
    )
    return parser.parse_args()


@dataclass
class FrameReq:
    row_idx: int
    episode_uid: str
    src_frame_idx: int
    next_frame_idx: int
    source_path: str


def _center_crop_ratio(frame_rgb: np.ndarray, ratio: float = 640.0 / 480.0) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    cur = w / max(h, 1)
    if cur > ratio:
        target_h = h
        target_w = int(round(h * ratio))
    elif cur < ratio:
        target_w = w
        target_h = int(round(w / ratio))
    else:
        return frame_rgb
    y0 = max((h - target_h) // 2, 0)
    x0 = max((w - target_w) // 2, 0)
    return frame_rgb[y0 : y0 + target_h, x0 : x0 + target_w]


def _preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb = _center_crop_ratio(frame_rgb)
    frame_rgb = cv2.resize(frame_rgb, (320, 240), interpolation=cv2.INTER_LINEAR)
    return frame_rgb.astype(np.float32) / 255.0


class SequentialVideoReader:
    """Video reader that avoids costly random seeks by reading sequentially."""

    def __init__(self, cap: cv2.VideoCapture, source_path: str) -> None:
        self._cap = cap
        self._source_path = source_path
        self._cur_pos = 0

    def read_frame(self, frame_idx: int) -> np.ndarray:
        if frame_idx < self._cur_pos:
            # Backward seek required.
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            self._cur_pos = int(frame_idx)
        # Skip forward sequentially (faster than seek for small gaps).
        while self._cur_pos < frame_idx:
            ok, _ = self._cap.read()
            if not ok:
                raise RuntimeError(f"Failed to skip to frame {frame_idx} from {self._source_path}")
            self._cur_pos += 1
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to decode frame {frame_idx} from {self._source_path}")
        self._cur_pos += 1
        return frame


def _read_frame(cap: cv2.VideoCapture, frame_idx: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to decode frame {frame_idx}")
    return frame


def _jpeg_item_to_bgr(frame_item: Any, frame_idx: int) -> np.ndarray:
    def _ndarray_to_bytes(arr: np.ndarray, idx: int) -> bytes:
        if arr.shape == ():
            scalar = arr.item()
            if isinstance(scalar, (bytes, bytearray, memoryview, np.bytes_)):
                return bytes(scalar)
            if isinstance(scalar, np.void):
                return bytes(scalar.tobytes())
            if np.issubdtype(arr.dtype, np.integer):
                return np.array([scalar], dtype=np.uint8).tobytes()
        if arr.dtype == np.uint8:
            return np.ascontiguousarray(arr).reshape(-1).tobytes()
        if np.issubdtype(arr.dtype, np.integer):
            # Some zarr codecs may return int arrays for variable-length bytes.
            return np.ascontiguousarray(arr.astype(np.uint8, copy=False)).reshape(-1).tobytes()
        if arr.dtype.kind in ("S", "a"):
            # Fixed-size byte strings, e.g. dtype='|S53769'
            return np.ascontiguousarray(arr).reshape(-1).tobytes()
        if arr.dtype.kind == "V":
            # Raw/void bytes payload.
            return np.ascontiguousarray(arr).reshape(-1).tobytes()
        if arr.dtype == object:
            # Common case: array([b'...'], dtype=object) or nested uint8 arrays.
            flat = arr.reshape(-1).tolist()
            chunks: list[bytes] = []
            for x in flat:
                if isinstance(x, (bytes, bytearray, memoryview, np.bytes_)):
                    chunks.append(bytes(x))
                elif isinstance(x, np.ndarray):
                    chunks.append(_ndarray_to_bytes(x, idx))
                else:
                    raise RuntimeError(
                        f"Unexpected object element type at frame {idx}: {type(x)}"
                    )
            return b"".join(chunks)
        raise RuntimeError(
            f"Unexpected ndarray payload at frame {idx}: dtype={arr.dtype}, shape={arr.shape}"
        )

    jpeg_bytes: bytes | None = None

    if isinstance(frame_item, (bytes, bytearray, memoryview, np.bytes_)):
        jpeg_bytes = bytes(frame_item)
    elif isinstance(frame_item, np.ndarray):
        if frame_item.dtype == np.uint8 and frame_item.ndim == 1:
            jpeg_bytes = frame_item.tobytes()
        elif frame_item.dtype == object and frame_item.shape == ():
            # zarr may return variable-length bytes as object scalar ndarray.
            inner = frame_item.item()
            if isinstance(inner, (bytes, bytearray, memoryview, np.bytes_)):
                jpeg_bytes = bytes(inner)
            elif isinstance(inner, np.ndarray):
                jpeg_bytes = _ndarray_to_bytes(inner, frame_idx)
            else:
                raise RuntimeError(
                    f"Unexpected zarr object scalar payload at index {frame_idx}: "
                    f"type={type(inner)}"
                )
        else:
            jpeg_bytes = _ndarray_to_bytes(frame_item, frame_idx)
    else:
        raise RuntimeError(
            f"Unexpected zarr image frame type at index {frame_idx}: {type(frame_item)}"
        )

    if not jpeg_bytes:
        raise RuntimeError(f"Empty jpeg bytes at frame {frame_idx}")

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Failed to decode jpeg bytes at frame {frame_idx}")
    return frame


class ZarrFrontReader:
    def __init__(self, episode_dir: str) -> None:
        try:
            import zarr  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "zarr package is required for --frame_source egoverse_zarr. "
                "Please install zarr in your environment."
            ) from exc

        self._group = zarr.open_group(episode_dir, mode="r")
        if "images.front_1" not in self._group:
            raise KeyError(f"{episode_dir} missing images.front_1")
        self._images = self._group["images.front_1"]
        self._cache: list = list(self._images[:])

    def read_frame(self, frame_idx: int) -> np.ndarray:
        frame_item = self._cache[int(frame_idx)]
        return _jpeg_item_to_bgr(frame_item, frame_idx)


def _load_manifest(path: Path):
    import pandas as pd  # type: ignore

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported manifest suffix: {suffix}")


def _expand_index_to_manifest(
    index_path: Path,
    frame_source: str,
    shard_idx: int | None = None,
    num_shards: int | None = None,
    stride: int = 1,
) -> Any:
    """Expand index JSONL directly to a frame manifest (stride=1, all frames).

    This skips the separate build_egodex/egoverse_5hz_manifest.py step entirely.
    Supports both EgoDex (mp4) and EgoVerse (egoverse_zarr) index formats.
    If shard_idx/num_shards are set, only episodes belonging to the shard are expanded.
    """
    import hashlib as _hl

    import pandas as pd  # type: ignore

    def _in_shard(ep: str) -> bool:
        if shard_idx is None:
            return True
        return int(_hl.md5(ep.encode()).hexdigest(), 16) % num_shards == shard_idx

    rows: list[dict[str, Any]] = []
    skipped_eps = 0
    kept_eps = 0
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0:
                continue
            if frame_source == "mp4" and not rec.get("mp4_exists", False):
                continue
            if frame_source == "egoverse_zarr" and not rec.get("has_front_camera", False):
                continue
            ep_uid = rec["episode_uid"]
            if not _in_shard(str(ep_uid)):
                skipped_eps += 1
                continue
            kept_eps += 1
            if frame_source == "mp4":
                source_col = "mp4_path"
                source_val = rec.get("mp4_path", "")
            else:
                source_col = "episode_dir"
                source_val = rec.get("episode_dir", "")
            task = rec.get("task_text", "") or rec.get("task", "") or rec.get("active_prompt", "")
            for fid in range(0, n, stride):
                rows.append(
                    {
                        "episode_uid": ep_uid,
                        "src_frame_idx": fid,
                        "stride": stride,
                        source_col: source_val,
                        "task": task,
                        "active_prompt": task,
                    }
                )
    if shard_idx is not None:
        print(f"[shard {shard_idx}/{num_shards}] episodes: kept={kept_eps}, skipped={skipped_eps}")
    return pd.DataFrame(rows)


def _prepare_requests_from_index(
    index_path: Path,
    frame_source: str,
    boundary_mode: str,
    stride: int = 1,
    shard_idx: int | None = None,
    num_shards: int | None = None,
    done_eps: set[str] | None = None,
) -> tuple[list[FrameReq], int]:
    """Build FrameReq list directly from index JSONL without intermediate DataFrame.

    Returns (reqs, num_episodes).
    """
    import hashlib as _hl

    def _in_shard(ep: str) -> bool:
        if shard_idx is None:
            return True
        return int(_hl.md5(ep.encode()).hexdigest(), 16) % num_shards == shard_idx

    reqs: list[FrameReq] = []
    num_episodes = 0
    row_idx = 0

    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0:
                continue
            if frame_source == "mp4" and not rec.get("mp4_exists", False):
                continue
            if frame_source == "egoverse_zarr" and not rec.get("has_front_camera", False):
                continue
            ep_uid = str(rec["episode_uid"])
            if not _in_shard(ep_uid):
                continue
            if done_eps and ep_uid in done_eps:
                continue

            source_path = rec.get("mp4_path", "") if frame_source == "mp4" else rec.get("episode_dir", "")
            num_episodes += 1
            max_src = n - 1
            for fid in range(0, n, stride):
                nxt = fid + stride
                if nxt > max_src:
                    if boundary_mode == "drop":
                        continue
                    nxt = max_src
                reqs.append(
                    FrameReq(
                        row_idx=row_idx,
                        episode_uid=ep_uid,
                        src_frame_idx=fid,
                        next_frame_idx=nxt,
                        source_path=source_path,
                    )
                )
                row_idx += 1

    return reqs, num_episodes


def _prepare_requests(df, boundary_mode: str, frame_source: str) -> list[FrameReq]:
    reqs: list[FrameReq] = []
    need_cols = {"episode_uid", "src_frame_idx", "stride"}
    if frame_source == "mp4":
        need_cols.add("mp4_path")
    elif frame_source == "egoverse_zarr":
        need_cols.add("episode_dir")
    else:
        raise ValueError(f"Unsupported frame_source: {frame_source}")
    miss = need_cols - set(df.columns)
    if miss:
        raise KeyError(f"Manifest missing columns: {sorted(miss)}")

    # Precompute max source frame index per episode from manifest itself.
    ep_max = df.groupby("episode_uid")["src_frame_idx"].max().to_dict()
    for i, row in enumerate(df.itertuples(index=False)):
        ep = str(getattr(row, "episode_uid"))
        src = int(getattr(row, "src_frame_idx"))
        stride = int(getattr(row, "stride"))
        max_src = int(ep_max[ep])
        nxt = src + stride
        if nxt > max_src:
            if boundary_mode == "drop":
                continue
            nxt = max_src
        reqs.append(
            FrameReq(
                row_idx=i,
                episode_uid=ep,
                src_frame_idx=src,
                next_frame_idx=nxt,
                source_path=(
                    str(getattr(row, "mp4_path"))
                    if frame_source == "mp4"
                    else str(getattr(row, "episode_dir"))
                ),
            )
        )
    return reqs


def _load_lam(lam_root: Path, ckpt_path: Path, device: str):
    import torch

    if not lam_root.exists():
        raise FileNotFoundError(f"lam_root not found: {lam_root}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"lam_ckpt not found: {ckpt_path}")

    sys.path.insert(0, str(lam_root.resolve()))
    from lam.model import LAM  # type: ignore

    # Read hyperparameters from Lightning checkpoint, then construct manually.
    # (load_from_checkpoint fails due to _instantiator incompatibility across lightning versions)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters", {})
    lam_wrapper = LAM(
        image_channels=hparams.get("image_channels", 3),
        lam_model_dim=hparams.get("lam_model_dim", 512),
        lam_latent_dim=hparams.get("lam_latent_dim", 32),
        lam_patch_size=hparams.get("lam_patch_size", 16),
        lam_enc_blocks=hparams.get("lam_enc_blocks", 8),
        lam_dec_blocks=hparams.get("lam_dec_blocks", 8),
        lam_num_heads=hparams.get("lam_num_heads", 8),
    )
    missing, unexpected = lam_wrapper.load_state_dict(ckpt["state_dict"], strict=False)
    if missing:
        print(f"[LAM] missing keys: {len(missing)}")
    if unexpected:
        print(f"[LAM] unexpected keys: {len(unexpected)}")
    del ckpt
    lam_wrapper.eval()
    lam_wrapper.to(device)
    return lam_wrapper, torch


def _shard_filter_episodes(df, shard_idx: int, num_shards: int):
    """Filter manifest to only include episodes belonging to this shard."""
    import hashlib as _hl

    eps = df["episode_uid"].astype(str).unique()
    keep = {ep for ep in eps if int(_hl.md5(ep.encode()).hexdigest(), 16) % num_shards == shard_idx}
    return df[df["episode_uid"].astype(str).isin(keep)].copy()


def main() -> None:
    args = parse_args()

    # Validate shard args.
    if (args.shard_idx is None) != (args.num_shards is None):
        raise ValueError("--shard_idx and --num_shards must both be set or both omitted")
    if args.shard_idx is not None:
        if args.shard_idx < 0 or args.shard_idx >= args.num_shards:
            raise ValueError(f"shard_idx={args.shard_idx} out of range [0, {args.num_shards})")

    if args.manifest is None and args.index_jsonl is None:
        raise ValueError("Either --manifest or --index_jsonl must be provided")

    out_pq = Path(args.output_parquet)
    parts_dir = out_pq.parent / (out_pq.stem + "_parts")
    effective_stride = args.stride if args.stride is not None else 1

    # Optional explicit episode allow-list (overrides shard-hash filtering).
    episode_filter: set[str] | None = None
    if args.episode_list is not None:
        _elp = Path(args.episode_list)
        if not _elp.exists():
            raise FileNotFoundError(f"episode_list not found: {_elp}")
        episode_filter = {
            ln.strip()
            for ln in _elp.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        print(f"[episode_list] loaded {len(episode_filter)} episode_uids from {_elp}")

    # Collect already-done episodes for resume.
    done_eps: set[str] = set()
    if args.resume:
        import pyarrow.parquet as pq_resume  # type: ignore

        try:
            if parts_dir.exists():
                for pf in sorted(parts_dir.glob("part_*.parquet")):
                    try:
                        t = pq_resume.read_table(pf, columns=["episode_uid"])
                        done_eps.update(t.column("episode_uid").to_pylist())
                    except Exception:  # noqa: BLE001
                        pass
            if out_pq.exists() and not done_eps:
                t = pq_resume.read_table(out_pq, columns=["episode_uid"])
                done_eps.update(t.column("episode_uid").to_pylist())
            if done_eps:
                print(f"[resume] found {len(done_eps)} completed episodes, will skip them")
        except Exception as exc:  # noqa: BLE001
            print(f"[resume] failed to read existing data ({exc}), starting fresh")
            done_eps = set()

    # --- Stream episodes from index JSONL or manifest, process one at a time ---
    import hashlib as _hl

    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore
    from tqdm import tqdm  # type: ignore

    def _in_shard(ep: str) -> bool:
        if args.shard_idx is None:
            return True
        return int(_hl.md5(ep.encode()).hexdigest(), 16) % args.num_shards == args.shard_idx

    # Build episode iterator: yields (ep_uid, source_path, num_frames, stride) one at a time.
    def _iter_episodes():
        if args.index_jsonl is not None:
            index_path = Path(args.index_jsonl)
            if not index_path.exists():
                raise FileNotFoundError(f"index_jsonl not found: {index_path}")
            with index_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("error"):
                        continue
                    n = int(rec.get("num_frames", -1))
                    if n <= 0 or n < args.min_frames:
                        continue
                    if args.frame_source == "mp4" and not rec.get("mp4_exists", False):
                        continue
                    if args.frame_source == "egoverse_zarr" and not rec.get("has_front_camera", False):
                        continue
                    ep_uid = str(rec["episode_uid"])
                    if episode_filter is not None:
                        if ep_uid not in episode_filter:
                            continue
                    elif not _in_shard(ep_uid):
                        continue
                    if ep_uid in done_eps:
                        continue
                    src = rec.get("mp4_path", "") if args.frame_source == "mp4" else rec.get("episode_dir", "")
                    yield ep_uid, src, n, effective_stride
        else:
            manifest_path = Path(args.manifest)
            if not manifest_path.exists():
                raise FileNotFoundError(f"manifest not found: {manifest_path}")
            manifest_df = _load_manifest(manifest_path)
            if args.shard_idx is not None:
                manifest_df = _shard_filter_episodes(manifest_df, args.shard_idx, args.num_shards)
            if args.max_rows is not None:
                manifest_df = manifest_df.head(int(args.max_rows)).copy()
            src_col = "mp4_path" if args.frame_source == "mp4" else "episode_dir"
            for ep_uid, ep_df in manifest_df.groupby("episode_uid", sort=True):
                ep_uid = str(ep_uid)
                if episode_filter is not None and ep_uid not in episode_filter:
                    continue
                if ep_uid in done_eps:
                    continue
                ep_df = ep_df.sort_values("src_frame_idx")
                n = int(ep_df["src_frame_idx"].max()) + 1
                stride = int(ep_df["stride"].iloc[0]) if "stride" in ep_df.columns else 1
                src = str(ep_df[src_col].iloc[0])
                yield ep_uid, src, n, stride

    def _merge_parts() -> None:
        """Concatenate the per-episode part files into the final shard parquet.

        A part is written whole at each episode boundary, so an unreadable one can
        only be a process killed mid-write -- and --resume, which skips parts it
        cannot read, has already redone that episode into a later part. Dropping
        it therefore loses nothing, but do it loudly: bailing out here with a
        clear message beats writing a silently short shard parquet that Step 4
        would happily consume.
        """
        part_files = sorted(parts_dir.glob("part_*.parquet"))
        if not part_files:
            return
        tables: list[Any] = []
        corrupt: list[Path] = []
        for pf in part_files:
            try:
                tables.append(pq.read_table(pf))
            except Exception as exc:  # noqa: BLE001
                corrupt.append(pf)
                print(f"[merge] unreadable part {pf.name}: {type(exc).__name__}: {exc}")
        if corrupt:
            if not args.drop_corrupt_parts:
                raise RuntimeError(
                    f"{len(corrupt)} unreadable part file(s) under {parts_dir}. "
                    f"They are leftovers from an interrupted run and their episodes "
                    f"have been redone; re-run this shard with --resume "
                    f"--drop_corrupt_parts to clear them and merge."
                )
            for pf in corrupt:
                pf.unlink()
                print(f"[merge] dropped truncated part {pf.name}")
        if not tables:
            return
        merged = pa.concat_tables(tables)
        pq.write_table(merged, str(out_pq))
        n_eps = len(merged.column("episode_uid").unique())
        print(f"[merge] {len(tables)} parts -> {out_pq} "
              f"({merged.num_rows:,} rows, {n_eps:,} episodes)")

    # Count episodes for progress bar (lightweight: just count, don't store).
    print("[stage] counting episodes...")
    total_eps = 0
    for _ in _iter_episodes():
        total_eps += 1
    if total_eps == 0:
        print("[extract_dreamdojo_latent_actions] no episodes to process.")
        if done_eps:
            # Still merge: a resumed run whose last episode finished just before
            # the process died would otherwise never produce the shard parquet,
            # leaving the work stranded in parts/ forever.
            print("[resume] all episodes already extracted; merging parts.")
            _merge_parts()
        return
    print(f"[stage] {total_eps} episodes to process")

    lam_wrapper, torch = _load_lam(
        lam_root=Path(args.lam_root),
        ckpt_path=Path(args.lam_ckpt),
        device=args.device,
    )

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    pq_schema = pa.schema(
        [
            pa.field("episode_uid", pa.string()),
            pa.field("src_frame_idx", pa.int64()),
            pa.field("latent_action", pa.list_(pa.float32())),
        ]
    )
    parts_dir.mkdir(parents=True, exist_ok=True)
    # Resume past the highest existing index rather than counting files: a
    # --drop_corrupt_parts run unlinks a part from the middle, and a count would
    # then point at a live file and overwrite it. The same dir is also reused
    # across redistribute rounds, so it routinely starts non-empty.
    _existing = [int(p.stem[5:]) for p in parts_dir.glob("part_*.parquet")
                 if p.stem[5:].isdigit()]
    part_counter = max(_existing) + 1 if _existing else 0
    total_written = 0
    pq_buffer: list[dict[str, Any]] = []

    def _flush_parquet() -> None:
        nonlocal part_counter, total_written
        if not pq_buffer:
            return
        table = pa.table(
            {
                "episode_uid": [r["episode_uid"] for r in pq_buffer],
                "src_frame_idx": [r["src_frame_idx"] for r in pq_buffer],
                "latent_action": [r["latent_action"] for r in pq_buffer],
            },
            schema=pq_schema,
        )
        part_path = parts_dir / f"part_{part_counter:06d}.parquet"
        pq.write_table(table, str(part_path))
        total_written += len(pq_buffer)
        part_counter += 1
        pq_buffer.clear()

    clip_buf: list[np.ndarray] = []
    meta_buf: list[tuple[str, int]] = []  # (episode_uid, src_frame_idx)

    def _flush_batch() -> None:
        if not clip_buf:
            return
        x = np.stack(clip_buf, axis=0)
        x_t = torch.from_numpy(x).to(args.device, non_blocking=True)
        with torch.no_grad():
            out = lam_wrapper.lam.encode(x_t)  # encode only, skip decode
            lat = out[args.latent_key].detach().float().cpu().numpy()
        for (ep, fid), z in zip(meta_buf, lat):
            pq_buffer.append(
                {"episode_uid": ep, "src_frame_idx": fid, "latent_action": z.flatten().tolist()}
            )
        clip_buf.clear()
        meta_buf.clear()

    ep_idx = 0
    import time as _time

    _start_time = _time.time()
    for ep_uid, source_path, num_frames, stride in _iter_episodes():
        ep_idx += 1
        elapsed = _time.time() - _start_time
        if True:
            rate = elapsed / ep_idx if ep_idx > 0 else 0
            eta = rate * (total_eps - ep_idx)
            eta_h, eta_m = int(eta // 3600), int((eta % 3600) // 60)
            print(
                f"Extracting: {ep_idx}/{total_eps} "
                f"({100*ep_idx//total_eps}%) "
                f"[{int(elapsed//60):02d}:{int(elapsed%60):02d}, {rate:.1f}s/ep, "
                f"ETA {eta_h}h{eta_m:02d}m] "
                f"rows={total_written}",
                flush=True,
            )

        if args.frame_source == "mp4":
            try:
                import decord  # type: ignore
                decord.bridge.set_bridge("native")
                vr = decord.VideoReader(source_path, num_threads=1)
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] cannot open video: {source_path}, {exc}")
                continue

            max_valid = len(vr) - 1
            prev_pp: np.ndarray | None = None
            prev_idx: int | None = None

            for fid in range(0, num_frames - stride, stride):
                nxt = fid + stride
                if nxt > max_valid:
                    break
                try:
                    if prev_pp is not None and fid == prev_idx:
                        p0 = prev_pp
                    else:
                        f0 = vr[fid].asnumpy()
                        f0 = _center_crop_ratio(f0)
                        f0 = cv2.resize(f0, (320, 240), interpolation=cv2.INTER_LINEAR)
                        p0 = f0.astype(np.float32) / 255.0
                    f1 = vr[nxt].asnumpy()
                    f1 = _center_crop_ratio(f1)
                    f1 = cv2.resize(f1, (320, 240), interpolation=cv2.INTER_LINEAR)
                    p1 = f1.astype(np.float32) / 255.0
                    prev_pp = p1
                    prev_idx = nxt
                except Exception as exc:  # noqa: BLE001
                    prev_pp = None
                    prev_idx = None
                    continue
                clip_buf.append(np.stack([p0, p1], axis=0))
                meta_buf.append((ep_uid, fid))
                if len(clip_buf) >= int(args.batch_size):
                    _flush_batch()
            del vr
        else:
            try:
                zarr_reader = ZarrFrontReader(source_path)
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] cannot open zarr: {source_path}, {exc}")
                continue
            for fid in range(0, num_frames - stride, stride):
                nxt = fid + stride
                try:
                    f0 = zarr_reader.read_frame(fid)
                    f1 = zarr_reader.read_frame(nxt)
                    p0 = _preprocess_frame(f0)
                    p1 = _preprocess_frame(f1)
                except Exception:  # noqa: BLE001
                    continue
                clip_buf.append(np.stack([p0, p1], axis=0))
                meta_buf.append((ep_uid, fid))
                if len(clip_buf) >= int(args.batch_size):
                    _flush_batch()

        _flush_batch()
        _flush_parquet()

    _flush_parquet()
    _merge_parts()

    # Optional JSONL output.
    if args.save_jsonl:
        import pandas as pd  # type: ignore

        out_jsonl = Path(args.save_jsonl)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_df = pd.read_parquet(out_pq)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for row in out_df.to_dict(orient="records"):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  output_jsonl: {out_jsonl}")

    # Optional NPZ output.
    if args.output_npz:
        import pandas as pd  # type: ignore

        out_npz = Path(args.output_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        out_df = pd.read_parquet(out_pq)
        np.savez(
            out_npz,
            episode_uid=out_df["episode_uid"].astype(str).to_numpy() if len(out_df) else np.array([], dtype=str),
            src_frame_idx=(
                out_df["src_frame_idx"].astype(np.int64).to_numpy()
                if len(out_df)
                else np.array([], dtype=np.int64)
            ),
            latent_action=(
                np.asarray(out_df["latent_action"].tolist(), dtype=np.float32)
                if len(out_df)
                else np.empty((0, 0), dtype=np.float32)
            ),
        )
        print(f"  output_npz: {out_npz}")

    print("[extract_dreamdojo_latent_actions] done")
    print(f"  episodes: {total_eps}")
    print(f"  extracted_rows: {total_written}")
    print(f"  latent_key: {args.latent_key}")
    print(f"  output_parquet: {out_pq}")
    if args.shard_idx is not None:
        print(f"  shard: {args.shard_idx}/{args.num_shards}")


if __name__ == "__main__":
    main()
