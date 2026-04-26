import hashlib
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torchvision.io import read_image
from tqdm import tqdm

from fastwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
from fastwam.datasets.lerobot.base_lerobot_dataset import sliding_window_with_replication
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json, save_dataset_stats_to_json
from fastwam.utils import misc
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

STATE_DIM = 43
ACTION_DIM = 78


@dataclass
class _RawEpisode:
    episode_dir: Path
    task_name: str
    task: str
    state: torch.Tensor
    action: torch.Tensor
    image_paths: list[Path]

    @property
    def length(self) -> int:
        return int(self.state.shape[0])


class G1SonicRawDataset(torch.utils.data.Dataset):
    """Read raw 0422 G1 SONIC JSON/JPG episodes directly for FastWAM training.

    The model-facing contract matches RobotVideoDataset:
      video   [3, 9, H, W]
      action  [24, 78] = hand_joints[14] + token[64]
      proprio [24, 43] = qpos[29] + hand_joints[14]
    """

    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        task_mapping_json: str,
        num_frames: int = 25,
        video_size: list[int] = [176, 320],
        camera_dir: str = "color",
        processor=None,
        text_embedding_cache_dir: Optional[str] = None,
        context_len: int = 128,
        pretrained_norm_stats: Optional[str] = None,
        val_set_proportion: float = 0.05,
        is_training_set: bool = False,
        global_sample_stride: int = 1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: Optional[str] = None,
        override_instruction: Optional[str] = None,
        seed: int = 42,
        max_episodes_per_task: Optional[int] = None,
    ):
        self.dataset_dirs = _as_str_list(dataset_dirs)
        if not self.dataset_dirs:
            raise ValueError("G1SonicRawDataset requires at least one dataset dir.")

        self.shape_meta = OmegaConf.to_container(shape_meta, resolve=True)
        self.task_mapping_json = str(task_mapping_json)
        self.task_mapping = _load_task_mapping(self.task_mapping_json)

        self.num_frames = int(num_frames)
        self.action_size = self.num_frames - 1
        self.global_sample_stride = int(global_sample_stride)
        self.action_video_freq_ratio = int(action_video_freq_ratio)
        self.video_size = list(video_size)
        self.camera_dir = str(camera_dir)
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = int(context_len)
        self.val_set_proportion = float(val_set_proportion)
        self.is_training_set = bool(is_training_set)
        self.skip_padding_as_possible = bool(skip_padding_as_possible)
        self.max_padding_retry = int(max_padding_retry)
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.seed = int(seed)
        self.max_episodes_per_task = max_episodes_per_task

        if self.concat_multi_camera is not None:
            raise ValueError("G1SonicRawDataset currently supports the head camera only; set concat_multi_camera=null.")
        if (self.num_frames - 1) % self.action_video_freq_ratio != 0:
            raise ValueError(
                f"num_frames-1 must be divisible by action_video_freq_ratio, got "
                f"{self.num_frames - 1} and {self.action_video_freq_ratio}"
            )
        if ((self.num_frames - 1) // self.action_video_freq_ratio) % 4 != 0:
            raise ValueError(
                "video frames must be divisible by 4 for tokenization, got "
                f"{(self.num_frames - 1) // self.action_video_freq_ratio}"
            )
        if self.global_sample_stride < 1:
            raise ValueError(f"global_sample_stride must be >= 1, got {self.global_sample_stride}")

        self.video_sample_indices = list(range(0, self.num_frames, self.action_video_freq_ratio))
        self.image_meta = self.shape_meta["images"]
        self.state_meta = self.shape_meta["state"]
        self.action_meta = self.shape_meta["action"]

        self.episodes = self._load_selected_episodes()
        if not self.episodes:
            split = "train" if self.is_training_set else "val"
            raise ValueError(f"No raw G1 SONIC episodes selected for {split} split from {self.dataset_dirs}.")

        self.samples: list[tuple[int, int]] = []
        for ep_idx, episode in enumerate(self.episodes):
            self.samples.extend((ep_idx, start_idx) for start_idx in range(episode.length))

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(args={"mean": 0.5, "std": 0.5})

        self.processor = None
        # Wan22Trainer expects val_dataset.lerobot_dataset.processor for eval postprocess.
        self.lerobot_dataset = self
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if self.is_training_set:
                processor.train()
            else:
                processor.eval()

            if not pretrained_norm_stats:
                if not self.is_training_set:
                    raise ValueError(
                        "pretrained_norm_stats must be provided for validation/test sets since "
                        "we don't want to calculate stats on them."
                    )
                if PartialState().is_main_process:
                    logger.info("Calculating raw G1 SONIC dataset stats for normalization...")
                    dataset_stats = self.get_dataset_stats(processor)
                    stats_path = os.path.join(misc.get_work_dir(), "dataset_stats.json")
                    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
                    save_dataset_stats_to_json(dataset_stats, stats_path)
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info("Using dataset stats: %s", pretrained_norm_stats)
                if PartialState().is_main_process:
                    stats_path = os.path.join(misc.get_work_dir(), "dataset_stats.json")
                    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
                    save_dataset_stats_to_json(dataset_stats, stats_path)

            processor.set_normalizer_from_stats(dataset_stats)
            self.processor = processor

        logger.info(
            "Loaded raw G1 SONIC %s dataset: %d episodes, %d frame-start samples.",
            "train" if self.is_training_set else "val",
            len(self.episodes),
            len(self.samples),
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_idx = int(idx)
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self._get(sample_idx)
            if not self.skip_padding_as_possible:
                break
            has_pad = (
                bool(sample["action_is_pad"].any().item())
                or bool(sample["image_is_pad"].any().item())
                or bool(sample["proprio_is_pad"].any().item())
            )
            if not has_pad or attempt >= self.max_padding_retry:
                break
            sample_idx = int(np.random.randint(len(self.samples)))
        return sample

    def _get(self, idx: int) -> dict[str, Any]:
        raw = self._get_raw_window(idx)
        if self.processor is not None:
            sample = self.processor.preprocess(raw)
        else:
            sample = raw

        image_is_pad = sample["image_is_pad"]
        video = sample["pixel_values"] if "pixel_values" in sample else torch.stack(
            [sample["images"][meta["key"]] for meta in self.image_meta], dim=0
        )
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :]
            num_cameras, t_video, c, h, w = video.shape
        else:
            if video.ndim != 4:
                raise ValueError(f"Expected video to have 4 or 5 dims, got {tuple(video.shape)}")
            video = video[self.video_sample_indices, :, :, :]
            t_video, c, h, w = video.shape
            num_cameras = 1
        image_is_pad = image_is_pad[self.video_sample_indices]

        video = video.view(num_cameras, t_video, c, h, w)
        if num_cameras > 1:
            raise ValueError("G1SonicRawDataset supports one camera for the FastWAM SONIC baseline.")
        video = video.squeeze(0)
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)
        video = video.permute(1, 0, 2, 3)

        action = sample["action"]
        proprio = sample["proprio"][:-1, :]
        if action.shape[0] % (video.shape[1] - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by video transitions, got {action.shape[0]} "
                f"and {video.shape[1] - 1}"
            )

        task = sample["instruction"]
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        context, context_mask = self._get_cached_text_context(instruction)
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)

        return {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
            "idx": sample["idx"],
        }

    def _get_raw_window(self, idx: int) -> dict[str, Any]:
        episode_idx, start_idx = self.samples[idx]
        episode = self.episodes[episode_idx]
        state_indices, state_pad = self._window_indices(episode.length, start_idx, self.num_frames)
        action_indices, action_pad = self._window_indices(episode.length, start_idx, self.action_size)

        images = [read_image(str(episode.image_paths[i])) for i in state_indices]
        image = torch.stack(images, dim=0)

        state = episode.state[state_indices].clone()
        action = episode.action[action_indices].clone()

        return {
            "idx": idx,
            "task": episode.task,
            "action": {"default": action},
            "state": {"default": state},
            "images": {"head": image},
            "action_is_pad": torch.as_tensor(action_pad, dtype=torch.bool),
            "state_is_pad": torch.as_tensor(state_pad, dtype=torch.bool),
            "image_is_pad": torch.as_tensor(state_pad, dtype=torch.bool),
        }

    def _window_indices(self, length: int, start_idx: int, window: int) -> tuple[list[int], list[bool]]:
        indices: list[int] = []
        is_pad: list[bool] = []
        for step in range(window):
            raw_idx = start_idx + step * self.global_sample_stride
            if raw_idx >= length:
                indices.append(length - 1)
                is_pad.append(True)
            else:
                indices.append(raw_idx)
                is_pad.append(False)
        return indices, is_pad

    def _load_selected_episodes(self) -> list[_RawEpisode]:
        episodes: list[_RawEpisode] = []
        task_dirs = self._discover_task_dirs()
        rng = np.random.default_rng(self.seed)

        for task_dir in task_dirs:
            episode_dirs = _discover_episode_dirs(task_dir)
            if self.max_episodes_per_task is not None:
                episode_dirs = episode_dirs[: int(self.max_episodes_per_task)]
            if not episode_dirs:
                logger.warning("No raw G1 SONIC episodes found under %s", task_dir)
                continue

            shuffled = list(range(len(episode_dirs)))
            rng.shuffle(shuffled)
            split_idx = int(len(episode_dirs) * (1 - self.val_set_proportion))
            if self.val_set_proportion > 0 and len(episode_dirs) > 1:
                split_idx = min(max(split_idx, 1), len(episode_dirs) - 1)
            selected = shuffled[:split_idx] if self.is_training_set else shuffled[split_idx:]
            if self.val_set_proportion <= 1e-6:
                selected = shuffled if self.is_training_set else []

            task_name = task_dir.name
            task_text = self.task_mapping.get(task_name)
            if task_text is None:
                raise KeyError(f"Task `{task_name}` not found in mapping JSON: {self.task_mapping_json}")

            for ep_i in sorted(selected):
                episodes.append(self._load_episode(episode_dirs[ep_i], task_name, task_text))
        return episodes

    def _discover_task_dirs(self) -> list[Path]:
        task_dirs: list[Path] = []
        seen: set[Path] = set()
        for raw_dir in self.dataset_dirs:
            path = Path(raw_dir).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Raw G1 SONIC dataset dir not found: {path}")

            candidates: list[Path]
            if _discover_episode_dirs(path):
                candidates = [path]
            else:
                candidates = [p for p in sorted(path.iterdir()) if p.is_dir() and p.name in self.task_mapping]

            for candidate in candidates:
                resolved = candidate.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                task_dirs.append(candidate)

        if not task_dirs:
            raise FileNotFoundError(f"No task dirs with episode_*/data.json found under {self.dataset_dirs}")
        return task_dirs

    def _load_episode(self, episode_dir: Path, task_name: str, task: str) -> _RawEpisode:
        with (episode_dir / "data.json").open("r", encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise ValueError(f"Expected list in {episode_dir / 'data.json'}, got {type(rows)}")

        states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        image_paths: list[Path] = []
        for row_idx, row in enumerate(rows):
            if "image" not in row:
                continue
            qpos = np.asarray(row["states"]["qpos"], dtype=np.float32)
            hand_state = np.asarray(row["states"]["hand_joints"], dtype=np.float32)
            hand_action = np.asarray(row["actions"]["hand_joints"], dtype=np.float32)
            token = np.asarray(row["actions"]["token"], dtype=np.float32)

            state = np.concatenate([qpos, hand_state], axis=0)
            action = np.concatenate([hand_action, token], axis=0)
            if state.shape[0] != STATE_DIM:
                raise ValueError(f"{episode_dir} frame {row_idx}: state dim {state.shape[0]} != {STATE_DIM}")
            if action.shape[0] != ACTION_DIM:
                raise ValueError(f"{episode_dir} frame {row_idx}: action dim {action.shape[0]} != {ACTION_DIM}")

            image_rel = Path(str(row["image"]))
            if self.camera_dir and image_rel.parts and image_rel.parts[0] != self.camera_dir:
                image_rel = Path(self.camera_dir) / image_rel.name
            image_path = episode_dir / image_rel
            if not image_path.exists():
                raise FileNotFoundError(f"Missing image for {episode_dir} frame {row_idx}: {image_path}")

            states.append(state)
            actions.append(action)
            image_paths.append(image_path)

        if not states:
            raise ValueError(f"No valid frames found in {episode_dir}")

        return _RawEpisode(
            episode_dir=episode_dir,
            task_name=task_name,
            task=task,
            state=torch.from_numpy(np.stack(states, axis=0)).float(),
            action=torch.from_numpy(np.stack(actions, axis=0)).float(),
            image_paths=image_paths,
        )

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(f"Cached `context` must be 2D [L, D], got {tuple(context.shape)} in {cache_path}")
        if context_mask.ndim != 1:
            raise ValueError(f"Cached `mask` must be 1D [L], got {tuple(context_mask.shape)} in {cache_path}")
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context length mismatch for {cache_path}: expected {self.context_len}, got {context.shape[0]}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask length mismatch for {cache_path}: expected {self.context_len}, got {context_mask.shape[0]}"
            )
        return context, context_mask

    def _get_episode_data(self, episode_idx: int) -> dict[str, dict[str, torch.Tensor]]:
        episode = self.episodes[episode_idx]
        return {
            "state": {"default": episode.state.unsqueeze(1).float()},
            "action": {"default": sliding_window_with_replication(episode.action.float(), self.action_size)},
        }

    def get_dataset_stats(self, preprocessor):
        state_min = defaultdict(list)
        state_max = defaultdict(list)
        state_mean = defaultdict(list)
        state_var = defaultdict(list)
        state_q01 = defaultdict(list)
        state_q99 = defaultdict(list)

        action_min = defaultdict(list)
        action_max = defaultdict(list)
        action_mean = defaultdict(list)
        action_var = defaultdict(list)
        action_q01 = defaultdict(list)
        action_q99 = defaultdict(list)

        for episode_idx in tqdm(range(len(self.episodes)), desc="Iterating raw G1 SONIC dataset to get normalization"):
            batch = self._get_episode_data(episode_idx)
            batch = preprocessor.action_state_transform(batch)

            for meta in self.state_meta:
                key = meta["key"]
                cur_state = batch["state"][key]
                state_min[key].append(cur_state.amin(0))
                state_max[key].append(cur_state.amax(0))
                state_mean[key].append(cur_state.mean(0))
                state_var[key].append(cur_state.var(0))
                state_q01[key].append(torch.quantile(cur_state, 0.01, dim=0, keepdim=False))
                state_q99[key].append(torch.quantile(cur_state, 0.99, dim=0, keepdim=False))

            for meta in self.action_meta:
                key = meta["key"]
                cur_action = batch["action"][key]
                action_min[key].append(cur_action.amin(0))
                action_max[key].append(cur_action.amax(0))
                action_mean[key].append(cur_action.mean(0))
                action_var[key].append(cur_action.var(0))
                action_q01[key].append(torch.quantile(cur_action, 0.01, dim=0, keepdim=False))
                action_q99[key].append(torch.quantile(cur_action, 0.99, dim=0, keepdim=False))

        def get_mean_std(means, vars_):
            means = torch.stack(means)
            vars_ = torch.stack(vars_)
            stepwise_mean = means.mean(0)
            stepwise_std = (vars_ + (means - stepwise_mean) ** 2).mean(0).sqrt()
            global_mean = means.mean((0, 1))
            global_std = (vars_ + (means - global_mean) ** 2).mean((0, 1)).sqrt()
            return stepwise_mean, stepwise_std, global_mean, global_std

        stats = {
            "state": defaultdict(dict),
            "action": defaultdict(dict),
            "num_episodes": len(self.episodes),
            "num_transition": len(self.samples),
        }
        for meta in self.state_meta:
            key = meta["key"]
            stats["state"][key]["stepwise_min"] = torch.stack(state_min[key]).amin(0)
            stats["state"][key]["stepwise_max"] = torch.stack(state_max[key]).amax(0)
            stats["state"][key]["global_min"] = stats["state"][key]["stepwise_min"].amin(0)
            stats["state"][key]["global_max"] = stats["state"][key]["stepwise_max"].amax(0)
            stats["state"][key]["stepwise_q01"] = torch.stack(state_q01[key]).amin(0)
            stats["state"][key]["stepwise_q99"] = torch.stack(state_q99[key]).amax(0)
            stats["state"][key]["global_q01"] = stats["state"][key]["stepwise_q01"].amin(0)
            stats["state"][key]["global_q99"] = stats["state"][key]["stepwise_q99"].amax(0)
            (
                stats["state"][key]["stepwise_mean"],
                stats["state"][key]["stepwise_std"],
                stats["state"][key]["global_mean"],
                stats["state"][key]["global_std"],
            ) = get_mean_std(state_mean[key], state_var[key])

        for meta in self.action_meta:
            key = meta["key"]
            stats["action"][key]["stepwise_min"] = torch.stack(action_min[key]).amin(0)
            stats["action"][key]["stepwise_max"] = torch.stack(action_max[key]).amax(0)
            stats["action"][key]["global_min"] = stats["action"][key]["stepwise_min"].amin(0)
            stats["action"][key]["global_max"] = stats["action"][key]["stepwise_max"].amax(0)
            stats["action"][key]["stepwise_q01"] = torch.stack(action_q01[key]).amin(0)
            stats["action"][key]["stepwise_q99"] = torch.stack(action_q99[key]).amax(0)
            stats["action"][key]["global_q01"] = stats["action"][key]["stepwise_q01"].amin(0)
            stats["action"][key]["global_q99"] = stats["action"][key]["stepwise_q99"].amax(0)
            (
                stats["action"][key]["stepwise_mean"],
                stats["action"][key]["stepwise_std"],
                stats["action"][key]["global_mean"],
                stats["action"][key]["global_std"],
            ) = get_mean_std(action_mean[key], action_var[key])

        return stats


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    return [str(v) for v in value]


def _load_task_mapping(path: str) -> dict[str, str]:
    mapping_path = Path(path).expanduser()
    if not mapping_path.exists():
        raise FileNotFoundError(f"Task mapping JSON not found: {mapping_path}")
    with mapping_path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    if not isinstance(mapping, dict):
        raise ValueError(f"Task mapping JSON must be an object: {mapping_path}")
    return {str(k): str(v) for k, v in mapping.items()}


def _discover_episode_dirs(task_dir: Path) -> list[Path]:
    def episode_key(path: Path):
        suffix = path.name.rsplit("_", 1)[-1]
        return (0, int(suffix)) if suffix.isdigit() else (1, path.name)

    return sorted(
        [p for p in task_dir.glob("episode_*") if p.is_dir() and (p / "data.json").exists()],
        key=episode_key,
    )
