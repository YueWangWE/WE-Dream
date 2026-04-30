#!/usr/bin/env python3
"""Open-loop evaluation for FastWAM on raw or converted G1 SONIC datasets."""

from __future__ import annotations

import argparse
import glob
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import hydra
from hydra.utils import instantiate
import imageio.v3 as iio
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch

from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.utils.config_resolvers import register_default_resolvers


STATE_DIM = 43
ACTION_DIM = 78
ACTION_HORIZON = 24
HAND_SLICE = slice(0, 14)
TOKEN_SLICE = slice(14, 78)


class G1SonicOpenLoopDataset:
    def __init__(self, roots: list[Path]):
        self.roots = roots
        self.episodes: list[dict[str, Any]] = []
        self.cum_lengths = [0]

        for root in roots:
            info_path = root / "meta" / "info.json"
            if not info_path.exists():
                raise FileNotFoundError(f"Missing {info_path}")
            with info_path.open("r", encoding="utf-8") as f:
                info = json.load(f)
            video_path_tpl = info.get("video_path")
            chunks_size = int(info.get("chunks_size", 1000))
            if not video_path_tpl:
                raise KeyError(f"Missing `video_path` in {info_path}")

            parquet_files = sorted((root / "data").rglob("episode_*.parquet"))
            if not parquet_files:
                raise FileNotFoundError(f"No episode_*.parquet found under {root / 'data'}")

            for parquet_path in parquet_files:
                table = pq.read_table(parquet_path)
                ep_id = int(parquet_path.stem.split("_")[-1])
                ep_chunk = ep_id // chunks_size
                video_path = root / video_path_tpl.format(
                    episode_chunk=ep_chunk,
                    video_key="observation.images.head",
                    episode_index=ep_id,
                )
                if not video_path.exists():
                    fallback = sorted(
                        glob.glob(
                            str(root / "videos" / "**" / "observation.images.head" / f"episode_{ep_id:06d}.mp4"),
                            recursive=True,
                        )
                    )
                    if not fallback:
                        raise FileNotFoundError(f"Missing video for episode {ep_id}: expected {video_path}")
                    video_path = Path(fallback[0])
                self.episodes.append(
                    {
                        "root": root,
                        "table": table,
                        "episode_id": ep_id,
                        "video_path": video_path,
                    }
                )
                self.cum_lengths.append(self.cum_lengths[-1] + table.num_rows)

        self.total_rows = self.cum_lengths[-1]

    def __len__(self) -> int:
        return self.total_rows

    def _locate(self, idx: int) -> tuple[int, int]:
        if idx < 0 or idx >= self.total_rows:
            raise IndexError(f"Index {idx} out of range [0, {self.total_rows})")
        lo, hi = 0, len(self.episodes)
        while lo < hi:
            mid = (lo + hi) // 2
            if idx < self.cum_lengths[mid + 1]:
                hi = mid
            else:
                lo = mid + 1
        return lo, idx - self.cum_lengths[lo]

    def valid_indices(self, action_horizon: int) -> list[int]:
        indices = []
        for ep_idx, ep in enumerate(self.episodes):
            n = int(ep["table"].num_rows)
            if n < action_horizon:
                continue
            start = self.cum_lengths[ep_idx]
            indices.extend(range(start, start + n - action_horizon + 1))
        return indices

    def get_state(self, idx: int) -> np.ndarray:
        ep_idx, row = self._locate(idx)
        table = self.episodes[ep_idx]["table"]
        return np.asarray(table.column("observation.state")[row].as_py(), dtype=np.float32)

    def get_action_chunk(self, idx: int, action_horizon: int) -> np.ndarray:
        ep_idx, row = self._locate(idx)
        table = self.episodes[ep_idx]["table"]
        if row + action_horizon > table.num_rows:
            raise IndexError(f"Action chunk crosses episode boundary: idx={idx}, horizon={action_horizon}")
        return np.stack(
            [
                np.asarray(table.column("action")[row + offset].as_py(), dtype=np.float32)
                for offset in range(action_horizon)
            ],
            axis=0,
        )

    def get_task(self, idx: int) -> str:
        ep_idx, row = self._locate(idx)
        table = self.episodes[ep_idx]["table"]
        try:
            return str(table.column("annotation.task")[row].as_py())
        except Exception:
            return ""

    def get_frame(self, idx: int) -> np.ndarray:
        ep_idx, row = self._locate(idx)
        video_path = self.episodes[ep_idx]["video_path"]
        return np.asarray(iio.imread(video_path, index=row), dtype=np.uint8)


class G1SonicRawOpenLoopDataset:
    def __init__(self, roots: list[Path], task_mapping_json: str):
        self.roots = roots
        self.task_mapping = self._load_task_mapping(task_mapping_json)
        self.episodes: list[dict[str, Any]] = []
        self.cum_lengths = [0]

        for root in roots:
            for task_dir in self._discover_task_dirs(root):
                task_name = task_dir.name
                task = self.task_mapping[task_name]
                for episode_dir in self._discover_episode_dirs(task_dir):
                    with (episode_dir / "data.json").open("r", encoding="utf-8") as f:
                        rows = json.load(f)
                    states = []
                    actions = []
                    image_paths = []
                    for row in rows:
                        if "image" not in row:
                            continue
                        state = np.concatenate(
                            [
                                np.asarray(row["states"]["qpos"], dtype=np.float32),
                                np.asarray(row["states"]["hand_joints"], dtype=np.float32),
                            ],
                            axis=0,
                        )
                        action = np.concatenate(
                            [
                                np.asarray(row["actions"]["hand_joints"], dtype=np.float32),
                                np.asarray(row["actions"]["token"], dtype=np.float32),
                            ],
                            axis=0,
                        )
                        image_path = episode_dir / str(row["image"])
                        if not image_path.exists():
                            raise FileNotFoundError(f"Missing raw image: {image_path}")
                        states.append(state)
                        actions.append(action)
                        image_paths.append(image_path)

                    if not states:
                        continue
                    state_arr = np.stack(states, axis=0)
                    action_arr = np.stack(actions, axis=0)
                    if state_arr.shape[-1] != STATE_DIM:
                        raise ValueError(f"{episode_dir}: state dim {state_arr.shape[-1]} != {STATE_DIM}")
                    if action_arr.shape[-1] != ACTION_DIM:
                        raise ValueError(f"{episode_dir}: action dim {action_arr.shape[-1]} != {ACTION_DIM}")
                    self.episodes.append(
                        {
                            "episode_dir": episode_dir,
                            "task": task,
                            "state": state_arr,
                            "action": action_arr,
                            "image_paths": image_paths,
                        }
                    )
                    self.cum_lengths.append(self.cum_lengths[-1] + state_arr.shape[0])

        self.total_rows = self.cum_lengths[-1]
        if not self.episodes:
            raise FileNotFoundError(f"No raw G1 SONIC episodes found under {roots}")

    def __len__(self) -> int:
        return self.total_rows

    def _locate(self, idx: int) -> tuple[int, int]:
        if idx < 0 or idx >= self.total_rows:
            raise IndexError(f"Index {idx} out of range [0, {self.total_rows})")
        lo, hi = 0, len(self.episodes)
        while lo < hi:
            mid = (lo + hi) // 2
            if idx < self.cum_lengths[mid + 1]:
                hi = mid
            else:
                lo = mid + 1
        return lo, idx - self.cum_lengths[lo]

    def valid_indices(self, action_horizon: int) -> list[int]:
        indices = []
        for ep_idx, ep in enumerate(self.episodes):
            n = int(ep["state"].shape[0])
            if n < action_horizon:
                continue
            start = self.cum_lengths[ep_idx]
            indices.extend(range(start, start + n - action_horizon + 1))
        return indices

    def get_state(self, idx: int) -> np.ndarray:
        ep_idx, row = self._locate(idx)
        return self.episodes[ep_idx]["state"][row].astype(np.float32)

    def get_action_chunk(self, idx: int, action_horizon: int) -> np.ndarray:
        ep_idx, row = self._locate(idx)
        action = self.episodes[ep_idx]["action"]
        if row + action_horizon > action.shape[0]:
            raise IndexError(f"Action chunk crosses episode boundary: idx={idx}, horizon={action_horizon}")
        return action[row : row + action_horizon].astype(np.float32)

    def get_task(self, idx: int) -> str:
        ep_idx, _ = self._locate(idx)
        return str(self.episodes[ep_idx]["task"])

    def get_frame(self, idx: int) -> np.ndarray:
        ep_idx, row = self._locate(idx)
        image_path = self.episodes[ep_idx]["image_paths"][row]
        with Image.open(image_path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)

    def _discover_task_dirs(self, root: Path) -> list[Path]:
        if self._discover_episode_dirs(root):
            if root.name not in self.task_mapping:
                raise KeyError(f"Raw task dir `{root.name}` missing from task mapping.")
            return [root]
        task_dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and p.name in self.task_mapping]
        if not task_dirs:
            raise FileNotFoundError(f"No raw task dirs found under {root}")
        return task_dirs

    @staticmethod
    def _discover_episode_dirs(task_dir: Path) -> list[Path]:
        def episode_key(path: Path):
            suffix = path.name.rsplit("_", 1)[-1]
            return (0, int(suffix)) if suffix.isdigit() else (1, path.name)

        return sorted(
            [p for p in task_dir.glob("episode_*") if p.is_dir() and (p / "data.json").exists()],
            key=episode_key,
        )

    @staticmethod
    def _load_task_mapping(task_mapping_json: str) -> dict[str, str]:
        mapping_path = Path(task_mapping_json).expanduser()
        if not mapping_path.exists():
            raise FileNotFoundError(f"Task mapping JSON not found: {mapping_path}")
        with mapping_path.open("r", encoding="utf-8") as f:
            mapping = json.load(f)
        return {str(k): str(v) for k, v in mapping.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="FastWAM .pt checkpoint")
    parser.add_argument(
        "--eval-mode",
        choices=["samples", "sequential"],
        default="samples",
        help="`samples` evaluates independent windows; `sequential` walks forward through episodes.",
    )
    parser.add_argument("--data-format", choices=["raw", "lerobot"], default="raw")
    parser.add_argument("--dataset-root", action="append", default=[], help="Raw task/root or converted dataset root")
    parser.add_argument("--dataset-roots-dir", default=None, help="Parent dir containing per-task raw or converted roots")
    parser.add_argument(
        "--task-mapping-json",
        default=None,
        help="Required for --data-format raw; defaults to FASTWAM_G1_SONIC_MAPPING_JSON.",
    )
    parser.add_argument("--dataset-stats", required=True, help="FastWAM dataset_stats.json from training")
    parser.add_argument("--task-config", default="g1_sonic_raw_1cam_320x192_24a")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--random-sample", action="store_true")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--rollout-episodes", type=int, default=1, help="Sequential mode: number of episodes to walk.")
    parser.add_argument("--rollout-steps", type=int, default=10, help="Sequential mode: max calls per episode.")
    parser.add_argument("--loop-stride", type=int, default=1, help="Sequential mode: global frame stride per policy call.")
    parser.add_argument("--rollout-episode-index", type=int, default=0, help="Sequential mode: first episode index to evaluate.")
    parser.add_argument("--rollout-start-local", type=int, default=0, help="Sequential mode: first local frame index in each selected episode.")
    parser.add_argument(
        "--exec-index",
        type=int,
        default=0,
        help="Sequential mode: action index from the predicted chunk to treat as the executed SONIC action.",
    )
    parser.add_argument("--action-horizon", type=int, default=ACTION_HORIZON)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rand-device", default="cpu")
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--output-dir", default="./evaluate_results/g1_sonic_open_loop")
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def resolve_dataset_roots(args: argparse.Namespace) -> list[Path]:
    roots = [Path(p).expanduser().resolve() for p in args.dataset_root]
    if args.dataset_roots_dir:
        parent = Path(args.dataset_roots_dir).expanduser().resolve()
        if not parent.is_dir():
            raise FileNotFoundError(f"--dataset-roots-dir not found: {parent}")
        if args.data_format == "lerobot":
            roots.extend(sorted(p for p in parent.iterdir() if (p / "meta" / "info.json").exists()))
        else:
            roots.append(parent)
    if not roots:
        raise ValueError("Provide --dataset-root at least once or --dataset-roots-dir.")
    return roots


def mixed_precision_to_dtype(name: str) -> torch.dtype:
    if name == "no":
        return torch.float32
    if name == "fp16":
        return torch.float16
    return torch.bfloat16


def compose_cfg(task_config: str):
    register_default_resolvers()
    config_dir = str(PROJECT_ROOT / "configs")
    overrides = [
        f"task={task_config}",
        "model.load_text_encoder=true",
        "model.skip_dit_load_from_pretrain=true",
        "model.action_dit_pretrained_path=null",
    ]
    with hydra.initialize_config_dir(config_dir=config_dir, version_base="1.3"):
        return hydra.compose(config_name="train", overrides=overrides)


def center_crop_resize_rgb(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    return np.asarray(resized.crop((left, top, left + width, top + height)), dtype=np.uint8)


def image_to_model_tensor(image_rgb: np.ndarray, model, width: int, height: int) -> torch.Tensor:
    image = np.ascontiguousarray(center_crop_resize_rgb(image_rgb, width=width, height=height).copy())
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device=model.device, dtype=model.torch_dtype)
    return tensor * (2.0 / 255.0) - 1.0


def normalize_state(processor, state: np.ndarray) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError("G1 SONIC FastWAM baseline expects a single merged state key.")
    state_key = state_meta[0]["key"]
    batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
    batch = processor.action_state_transform(batch)
    batch = processor.normalizer.forward(batch)
    return batch["state"][state_key]


def denormalize_action(processor, action: torch.Tensor) -> np.ndarray:
    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError("G1 SONIC FastWAM baseline expects a single merged action key.")
    action_key = action_meta[0]["key"]
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action [T,D] or [1,T,D], got {tuple(action.shape)}")
    normalizer = processor.normalizer.normalizers["action"][action_key]
    action = action.detach().to(device="cpu", dtype=torch.float32)
    return normalizer.backward(action).squeeze(0).numpy()


def save_plots(
    pred_flat: np.ndarray,
    gt_flat: np.ndarray,
    output_dir: Path,
    filename: str = "all_action_dims.png",
    title_prefix: str = "FastWAM G1 SONIC action dims",
) -> tuple[np.ndarray, float]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mse_dim = np.mean((pred_flat - gt_flat) ** 2, axis=0)
    overall_mse = float(np.mean(mse_dim))
    ncols = 6
    dim = pred_flat.shape[1]
    nrows = (dim + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    fig.suptitle(f"{title_prefix} (overall MSE={overall_mse:.6f})", fontsize=14)
    for i in range(dim):
        ax = axes[i // ncols][i % ncols]
        ax.plot(gt_flat[:, i], label="gt", alpha=0.75, lw=0.8)
        ax.plot(pred_flat[:, i], label="pred", alpha=0.75, lw=0.8)
        ax.set_title(f"dim {i} (MSE={mse_dim[i]:.4f})", fontsize=8)
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)
    for i in range(dim, nrows * ncols):
        axes[i // ncols][i % ncols].set_visible(False)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_dir / filename, dpi=180)
    plt.close(fig)
    return mse_dim, overall_mse


def infer_one_chunk(args, cfg, model, processor, dataset, idx: int) -> tuple[np.ndarray, np.ndarray, float, str]:
    task = dataset.get_task(idx)
    prompt = DEFAULT_PROMPT.format(task=task)
    state = dataset.get_state(idx)
    if state.shape[-1] != STATE_DIM:
        raise ValueError(f"Expected state dim {STATE_DIM}, got {state.shape}")
    image_h, image_w = cfg.data.train.video_size
    image = image_to_model_tensor(dataset.get_frame(idx), model, width=int(image_w), height=int(image_h))
    proprio = normalize_state(processor, state)

    infer_kwargs = {
        "prompt": prompt,
        "input_image": image,
        "action_horizon": args.action_horizon,
        "proprio": proprio,
        "num_inference_steps": args.num_inference_steps,
        "seed": args.seed,
        "rand_device": args.rand_device,
        "tiled": args.tiled,
    }
    if "num_video_frames" in inspect.signature(model.infer_action).parameters:
        infer_kwargs["num_video_frames"] = (int(cfg.data.train.num_frames) - 1) // int(
            cfg.data.train.action_video_freq_ratio
        ) + 1

    t0 = time.perf_counter()
    with torch.inference_mode():
        pred = model.infer_action(**infer_kwargs)
    elapsed = time.perf_counter() - t0

    pred_action = denormalize_action(processor, pred["action"])
    gt_action = dataset.get_action_chunk(idx, args.action_horizon)
    if pred_action.shape != gt_action.shape:
        raise ValueError(f"Pred/GT action shape mismatch: {pred_action.shape} vs {gt_action.shape}")
    if pred_action.shape[-1] != ACTION_DIM:
        raise ValueError(f"Expected action dim {ACTION_DIM}, got {pred_action.shape}")
    if not np.isfinite(pred_action).all():
        raise ValueError(f"Predicted action contains non-finite values at idx={idx}")
    return pred_action, gt_action, elapsed, task


def write_metric_files(
    pred_flat: np.ndarray,
    gt_flat: np.ndarray,
    output_dir: Path,
    times: list[float],
    filename: str = "mse.txt",
    plot_filename: str = "all_action_dims.png",
    title_prefix: str = "FastWAM G1 SONIC action dims",
) -> tuple[float, float, float]:
    mse_dim, overall_mse = save_plots(
        pred_flat,
        gt_flat,
        output_dir,
        filename=plot_filename,
        title_prefix=title_prefix,
    )
    hand_mse = float(np.mean((pred_flat[:, HAND_SLICE] - gt_flat[:, HAND_SLICE]) ** 2))
    token_mse = float(np.mean((pred_flat[:, TOKEN_SLICE] - gt_flat[:, TOKEN_SLICE]) ** 2))

    with (output_dir / filename).open("w", encoding="utf-8") as f:
        f.write(f"overall_mse,{overall_mse}\n")
        f.write(f"hand_joints_mse,{hand_mse}\n")
        f.write(f"token_mse,{token_mse}\n")
        if times:
            f.write(f"avg_inference_s,{float(np.mean(times))}\n")
        for i, value in enumerate(mse_dim):
            f.write(f"dim_{i},{float(value)}\n")
    return overall_mse, hand_mse, token_mse


def episode_length(episode: dict[str, Any]) -> int:
    if "table" in episode:
        return int(episode["table"].num_rows)
    if "state" in episode:
        return int(episode["state"].shape[0])
    raise KeyError(f"Cannot infer episode length from keys: {sorted(episode)}")


def sequential_indices(
    dataset,
    action_horizon: int,
    rollout_episodes: int,
    rollout_steps: int,
    stride: int,
    episode_index: int = 0,
    start_local: int = 0,
) -> list[int]:
    if stride <= 0:
        raise ValueError(f"--loop-stride must be > 0, got {stride}")
    if rollout_steps <= 0:
        raise ValueError(f"--rollout-steps must be > 0, got {rollout_steps}")
    if episode_index < 0:
        raise ValueError(f"--rollout-episode-index must be >= 0, got {episode_index}")
    if start_local < 0:
        raise ValueError(f"--rollout-start-local must be >= 0, got {start_local}")
    selected: list[int] = []
    used_episodes = 0
    for ep_idx, ep in enumerate(dataset.episodes):
        if ep_idx < episode_index:
            continue
        length = episode_length(ep)
        max_local_start = length - action_horizon
        if max_local_start < 0:
            continue
        used_episodes += 1
        global_start = dataset.cum_lengths[ep_idx]
        local = min(start_local, max_local_start)
        steps = 0
        while local <= max_local_start and steps < rollout_steps:
            selected.append(global_start + local)
            local += stride
            steps += 1
        if rollout_episodes > 0 and used_episodes >= rollout_episodes:
            break
    if not selected:
        raise RuntimeError("No sequential rollout indices available.")
    return selected


def evaluate(args: argparse.Namespace) -> None:
    roots = resolve_dataset_roots(args)
    if args.data_format == "raw":
        task_mapping_json = args.task_mapping_json or os.environ.get("FASTWAM_G1_SONIC_MAPPING_JSON")
        if not task_mapping_json:
            raise ValueError("Raw open-loop eval needs --task-mapping-json or FASTWAM_G1_SONIC_MAPPING_JSON.")
        dataset = G1SonicRawOpenLoopDataset(roots, task_mapping_json=task_mapping_json)
    else:
        dataset = G1SonicOpenLoopDataset(roots)
    if args.eval_mode == "sequential":
        valid_indices = sequential_indices(
            dataset,
            action_horizon=args.action_horizon,
            rollout_episodes=args.rollout_episodes,
            rollout_steps=args.rollout_steps,
            stride=args.loop_stride,
            episode_index=args.rollout_episode_index,
            start_local=args.rollout_start_local,
        )
    else:
        valid_indices = dataset.valid_indices(args.action_horizon)
        valid_indices = valid_indices[args.start_idx :]
        if not valid_indices:
            raise RuntimeError("No valid samples available for the requested action horizon/start index.")

        if args.random_sample:
            rng = random.Random(args.random_seed)
            rng.shuffle(valid_indices)
        if args.num_samples > 0:
            valid_indices = valid_indices[: args.num_samples]

    cfg = compose_cfg(args.task_config)
    model_dtype = mixed_precision_to_dtype(args.mixed_precision)
    model = instantiate(cfg.model, model_dtype=model_dtype, device=args.device)
    checkpoint_path = Path(args.checkpoint).expanduser()
    if checkpoint_path.is_dir():
        raise ValueError(
            f"FastWAM eval expects a .pt weights checkpoint, not a training state directory: {checkpoint_path}"
        )
    print(f"Loading FastWAM weights checkpoint: {checkpoint_path}")
    model.load_checkpoint(args.checkpoint)
    print("Loaded FastWAM weights checkpoint.")
    model.eval()

    processor = instantiate(cfg.data.train.processor).eval()
    dataset_stats = load_dataset_stats_from_json(args.dataset_stats)
    processor.set_normalizer_from_stats(dataset_stats)

    pred_chunks = []
    gt_chunks = []
    exec_pred = []
    exec_gt = []
    times = []

    print(f"Loaded {len(roots)} dataset root(s), {len(dataset)} rows.")
    print(f"Eval mode: {args.eval_mode}")
    print(f"Evaluating {len(valid_indices)} samples with action_horizon={args.action_horizon}.")
    print("FastWAM infer_action uses current image/proprio/prompt and per-call MoT video K/V cache.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "sonic_actions.jsonl"
    jsonl_f = jsonl_path.open("w", encoding="utf-8")
    for sample_i, idx in enumerate(valid_indices):
        pred_action, gt_action, elapsed, task = infer_one_chunk(args, cfg, model, processor, dataset, idx)
        times.append(elapsed)

        pred_chunks.append(pred_action)
        gt_chunks.append(gt_action)
        exec_idx = min(max(args.exec_index, 0), pred_action.shape[0] - 1)
        exec_pred.append(pred_action[exec_idx])
        exec_gt.append(gt_action[exec_idx])
        jsonl_f.write(
            json.dumps(
                {
                    "sample_index": sample_i,
                    "global_index": int(idx),
                    "task": task,
                    "exec_index": int(exec_idx),
                    "pred_action": pred_action[exec_idx].astype(float).tolist(),
                    "pred_action_hand_joints": pred_action[exec_idx, HAND_SLICE].astype(float).tolist(),
                    "pred_action_token": pred_action[exec_idx, TOKEN_SLICE].astype(float).tolist(),
                    "gt_action": gt_action[exec_idx].astype(float).tolist(),
                    "chunk_shape": list(pred_action.shape),
                    "inference_s": float(elapsed),
                },
                ensure_ascii=False,
            )
            + "\n"
        )

        if sample_i % max(1, args.log_every) == 0:
            print(f"  [{sample_i:>4d}/{len(valid_indices)}] idx={idx} infer={times[-1]:.3f}s task={task!r}")
    jsonl_f.close()

    pred_flat = np.concatenate(pred_chunks, axis=0)
    gt_flat = np.concatenate(gt_chunks, axis=0)
    pred_chunks_arr = np.stack(pred_chunks, axis=0)
    gt_chunks_arr = np.stack(gt_chunks, axis=0)
    np.save(output_dir / "pred_chunks.npy", pred_chunks_arr)
    np.save(output_dir / "gt_chunks.npy", gt_chunks_arr)
    np.save(output_dir / "pred_actions.npy", np.stack(exec_pred, axis=0))
    np.save(output_dir / "gt_actions.npy", np.stack(exec_gt, axis=0))

    overall_mse, hand_mse, token_mse = write_metric_files(
        pred_flat,
        gt_flat,
        output_dir,
        times,
        filename="mse.txt",
        plot_filename="all_action_dims.png",
        title_prefix="FastWAM G1 SONIC action chunks",
    )

    exec_overall_mse = exec_hand_mse = exec_token_mse = None
    if args.eval_mode == "sequential":
        exec_overall_mse, exec_hand_mse, exec_token_mse = write_metric_files(
            np.stack(exec_pred, axis=0),
            np.stack(exec_gt, axis=0),
            output_dir,
            times,
            filename="executed_mse.txt",
            plot_filename="executed_action_dims.png",
            title_prefix="FastWAM G1 SONIC executed actions",
        )

    print("=" * 60)
    print(f"Pred chunk array: {pred_chunks_arr.shape}")
    print(f"Executed SONIC action array: {(len(exec_pred), ACTION_DIM)}")
    print(f"Overall MSE: {overall_mse:.6f}")
    print(f"  hand_joints: {hand_mse:.6f}")
    print(f"  token      : {token_mse:.6f}")
    if exec_overall_mse is not None:
        print(f"Executed-action MSE: {exec_overall_mse:.6f}")
        print(f"  executed hand_joints: {exec_hand_mse:.6f}")
        print(f"  executed token      : {exec_token_mse:.6f}")
    print(f"Avg inference time: {float(np.mean(times)):.4f}s")
    print(f"SONIC action JSONL: {jsonl_path.resolve()}")
    print(f"Results saved to {output_dir.resolve()}")


def main() -> None:
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
