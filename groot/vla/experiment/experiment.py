import logging
import os
import time
from typing import Optional

# Must precede any transformers import, including the indirect one below via
# groot.vla.experiment.base. transformers.modeling_utils pulls in accelerate's deepspeed
# helpers, which import deepspeed, whose runtime.hybrid_engine reaches back into
# transformers.models.opt while modeling_utils is still half-initialised. The lazy-import
# wrapper raises that as a RuntimeError, which slips past hybrid_engine's
# `except (ImportError, AttributeError)` and kills the process. Letting deepspeed's own
# __init__ run first makes that reach-back resolve cleanly.
import deepspeed  # noqa: F401
import hydra
import numpy as np
from omegaconf import DictConfig
import torch

from groot.vla.experiment.base import BaseExperiment, BaseTrainer
from groot.vla.utils.action_args_override_utils import apply_action_overrides

logger = logging.getLogger(__name__)


INITIAL_ACTIONS_FILENAME = "initial_actions.npz"


class ForceRestart(ValueError):
    pass


class VLATrainer(BaseTrainer):
    def __init__(self, **kwargs):
        self.benchmark_time = kwargs.pop("benchmark_time", False)
        self.step_timer = None
        self.num_trials = kwargs.pop("num_trials", 10)
        self.curr_trial = 0
        self.all_times = []
        self.start_time = time.time()
        self.restart_max_seconds = kwargs.pop("restart_max_seconds", 0)
        import torch.distributed as dist

        self.rank = dist.get_rank()

        self.micro_global_step = 0

        super().__init__(**kwargs)

    def training_step(self, model, inputs, *args, **kwargs):
        self.micro_global_step += 1

        if hasattr(self.model.action_head, "global_step"):
            self.model.action_head.global_step = self.state.global_step

        if self.benchmark_time:
            if self.state.global_step % 100 == 0:
                if self.step_timer is not None:
                    elapsed_time = time.time() - self.step_timer
                    self.all_times.append(elapsed_time)
                    self.curr_trial += 1
                self.step_timer = time.time()
            if self.curr_trial >= self.num_trials:
                exit(0)
        if self.state.global_step % self.state.save_steps == 1:
            if self.restart_max_seconds > 0:
                cur_time = time.time()
                if (cur_time - self.start_time) > self.restart_max_seconds:
                    raise ForceRestart(f"Exceeded time limit {self.restart_max_seconds} seconds")
        loss_dict = super().training_step(model, inputs, *args, **kwargs)
        return loss_dict


class VLATrainerInferenceBenchmark(VLATrainer):

    def compute_loss(self, model, inputs, return_outputs=False):

        warmup_steps = 100
        measure_steps = 100

        model.eval()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            with torch.inference_mode():
                for i in range(warmup_steps):
                    action = model.module.get_action(inputs)
                    action.keys()

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_event.record()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            with torch.inference_mode():
                for i in range(measure_steps):
                    action = model.module.get_action(inputs)
                    action.keys()

        end_event.record()
        torch.cuda.synchronize()
        elapsed_time = start_event.elapsed_time(end_event)

        time_per_step = elapsed_time / measure_steps
        exit()


class VLAExperiment(BaseExperiment):

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        # Dump the initial actions
        if hasattr(self.train_dataset, "get_initial_actions"):
            # We only dump the initial actions for the real robot dataset
            # Sim dataset doesn't have this function
            """
            initial_actions: list[dict[str, dict[str, np.ndarray]]]
            0: (the first dataset)
                trajectory_name:
                action_key:
                    action: np.ndarray
            1: (the second dataset)
                ...
            """
            initial_actions = self.train_dataset.get_initial_actions()
            if len(initial_actions) > 0:
                initial_actions_path = self.exp_cfg_dir / INITIAL_ACTIONS_FILENAME
                np.savez(str(initial_actions_path), initial_actions)
                print("Successfully dumped initial actions")
            else:
                print("No initial actions to dump")


def _allow_numpy_rng_unpickling() -> None:
    """Let a resume read its own rng_state_*.pth under torch >= 2.6.

    Trainer._load_rng_state hardcodes torch.load(weights_only=True), so the numpy RNG
    state it wrote cannot be unpickled unless numpy's array reconstructor is on the
    allowlist. There is no way to pass extra globals through that call, so it has to be
    registered process-wide beforehand.

    The allowlist is keyed by f"{obj.__module__}.{obj.__name__}". Checkpoints pickled
    under numpy 2.x name `numpy._core.multiarray`, but numpy 1.26 ships `numpy/_core/`
    only as a forwarding shim whose objects still report `numpy.core.multiarray` — so
    registering the function plainly does not match, and the qualified name has to be
    pinned with the (obj, name) tuple form. Both spellings are registered so either
    numpy generation can read either vintage of checkpoint.
    """
    import importlib

    entries: list = [np.ndarray, np.dtype]
    for path in ("numpy._core.multiarray", "numpy.core.multiarray"):
        try:
            reconstruct = importlib.import_module(path)._reconstruct
        except (ImportError, AttributeError):
            continue
        entries.append((reconstruct, f"{path}._reconstruct"))

    # numpy >= 2 pickles an array's dtype as a dedicated class; the MT19937 state is
    # uint32, so UInt32DType is the one required here. These are inert type
    # descriptors, so allowlisting the whole family costs nothing.
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None:
        entries.extend(
            getattr(dtypes_mod, name)
            for name in dir(dtypes_mod)
            if name.endswith("DType") and isinstance(getattr(dtypes_mod, name), type)
        )

    torch.serialization.add_safe_globals(entries)


@hydra.main(config_path="../configs", config_name="conf", version_base=None)
def main(cfg):
    cfg = apply_action_overrides(cfg)

    _allow_numpy_rng_unpickling()

    training_backend = cfg.get("training_backend", "deepspeed")

    # --- Apply training runtime patches ---
    enable_training_patches = cfg.get("enable_training_patches", True)
    if enable_training_patches:
        from groot.vla.model.we_dream.patch.apply_patches import apply_training_patches

        patch_cfg = cfg.get("training_patches", {})

        compile_attention = patch_cfg.get("compile_attention", False)
        compile_mode = patch_cfg.get("compile_mode", "default")
        if training_backend == "fsdp2":
            compile_attention = patch_cfg.get("compile_attention", True)
            compile_mode = patch_cfg.get("compile_mode", "reduce-overhead")

        apply_training_patches(
            enable_vae_batch=patch_cfg.get("vae_batch", True),
            enable_compile_attention=compile_attention,
            compile_mode=compile_mode,
            enable_reentrant_ckpt=patch_cfg.get("reentrant_ckpt", True),
            enable_dynamo_config=patch_cfg.get("dynamo_config", True),
        )

    experiment = VLAExperiment(cfg)
    experiment.train()


if __name__ == "__main__":
    main()
