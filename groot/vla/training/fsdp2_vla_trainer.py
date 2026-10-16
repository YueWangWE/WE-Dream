"""FSDP2-aware VLATrainer.

Inherits from VLATrainer but overrides the distribution-related methods so
the model (already wrapped with ``fully_shard``) goes through HuggingFace
Trainer's loop without re-wrapping or DeepSpeed-specific code.
"""

import contextlib
import logging
import os
import warnings
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import TrainerCallback

from groot.vla.experiment.experiment import VLATrainer
from groot.vla.training.fsdp2_strategy import FSDP2Strategy
from groot.vla.training.fsdp_utils import (
    MODEL_DCP_DIR,
    OPTIM_DCP_DIR,
    FSDPModule,
    get_fsdp2_full_state_dict,
    has_sharded_checkpoint,
    load_sharded_model,
    load_sharded_optimizer,
    save_sharded_model,
    save_sharded_optimizer,
)

logger = logging.getLogger(__name__)

OPTIMIZER_NAME = "optimizer.pt"
SCHEDULER_NAME = "scheduler.pt"


class _FSDP2GradSyncCallback(TrainerCallback):
    """Inject FSDP2 gradient sync control into the training loop.

    HF Trainer uses ``accelerator.no_sync()`` for gradient accumulation,
    which doesn't work with FSDP2.  This callback calls
    ``model.set_requires_gradient_sync(False/True)`` at each step boundary
    instead.
    """

    def __init__(self, strategy: FSDP2Strategy):
        self.strategy = strategy

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if model is not None and isinstance(model, FSDPModule):
            model.set_requires_gradient_sync(True)


class FSDP2VLATrainer(VLATrainer):
    """VLATrainer with FSDP2 backend (replaces DeepSpeed ZeRO-3).

    The model must already be wrapped with ``FSDP2Strategy.wrap_model()``
    before being passed to this trainer.

    Key overrides:
    1. ``_wrap_model`` — skip Accelerate re-wrapping
    2. ``training_step`` — FSDP2 grad sync for gradient accumulation
    3. ``save_model`` / ``_load_from_checkpoint`` — sharded state dict I/O

    Gradient clipping is left to HuggingFace Trainer.  It reaches
    ``torch.nn.utils.clip_grad_norm_``, whose ``_foreach_norm`` is dispatched by
    DTensor to a ``_NormPartial`` placement, so the norm really is reduced
    across ranks and every rank applies the same coefficient.
    """

    def __init__(self, fsdp2_strategy: FSDP2Strategy, **kwargs):
        self.fsdp2_strategy = fsdp2_strategy
        # Tell Trainer the model is already distributed so it skips
        # _move_model_to_device and sets n_gpu=1 (correct for FSDP2).
        model = kwargs.get("model")
        if model is not None:
            model.is_parallelizable = True
            model.model_parallel = True
        super().__init__(**kwargs)
        self.add_callback(_FSDP2GradSyncCallback(self.fsdp2_strategy))

        # training_step calls loss.backward() directly rather than
        # accelerator.backward(), which is the only place Accelerate applies the
        # fp16 GradScaler. Unscaled fp16 gradients underflow to zero without
        # raising anything, so refuse fp16 instead of training a dead model.
        if getattr(self.args, "fp16", False):
            raise ValueError(
                "FSDP2VLATrainer does not support fp16: training_step bypasses "
                "Accelerate's GradScaler, so fp16 gradients would silently "
                "underflow to zero. Use bf16=true instead."
            )

        # Patch accelerator.prepare_model to skip DTensor/DDP check for
        # FSDP2 models — Accelerate doesn't know the model is already
        # sharded and tries to wrap it with DDP, which fails on DTensor.
        _orig_prepare_model = self.accelerator.prepare_model

        def _fsdp2_prepare_model(model, *args, **kwargs):
            if isinstance(model, FSDPModule):
                return model
            return _orig_prepare_model(model, *args, **kwargs)

        self.accelerator.prepare_model = _fsdp2_prepare_model

    # ------------------------------------------------------------------
    # 1. Skip Accelerate wrapping — model is already FSDP2-wrapped
    # ------------------------------------------------------------------
    def _wrap_model(self, model, training=True, dataloader=None):
        if training and isinstance(model, FSDPModule):
            return model
        return super()._wrap_model(model, training=training, dataloader=dataloader)

    # ------------------------------------------------------------------
    # 2. Training step: FSDP2 grad sync + backward
    # ------------------------------------------------------------------
    def training_step(
        self, model: nn.Module, inputs: dict[str, Any], num_items_in_batch=None
    ) -> torch.Tensor:
        """Override to manage FSDP2 gradient sync for micro-batches.

        The parent ``_inner_training_loop`` wraps non-final micro-batches in
        ``accelerator.no_sync()``, which is a no-op for FSDP2.  We instead
        control sync via ``set_requires_gradient_sync``.
        """
        self.micro_global_step += 1

        if hasattr(self.model, "action_head") and hasattr(self.model.action_head, "global_step"):
            self.model.action_head.global_step = self.state.global_step

        is_last_micro_batch = getattr(
            self.accelerator.gradient_state, "sync_gradients", True
        )

        if isinstance(model, FSDPModule):
            self.fsdp2_strategy.before_micro_batch(model, is_last_micro_batch)

        enable_profile = self.enable_profiling and self.current_step % self.profiling_steps == 0
        if enable_profile:
            from torch.profiler import ProfilerActivity, profile as torch_profile
            profile_context = torch_profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True,
                with_stack=True,
            )
        else:
            profile_context = contextlib.nullcontext()

        import time
        start_time = time.time()

        with self.timer.with_label("training_step"), profile_context as prof:
            model.train()
            inputs = self._prepare_inputs(inputs)

            # Required for torch.compile(mode="reduce-overhead") + gradient
            # checkpointing: tells PyTorch when CUDA Graph outputs from the
            # previous step can be reclaimed. Without this, gradient checkpointing
            # replays hit stale graph outputs. (cf. RLinf WEDreamPolicy.sft_forward)
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)

            del inputs

            if self.args.n_gpu > 1:
                loss = loss.mean()

            if not self.model_accepts_loss_kwargs and self.compute_loss_func is None:
                loss = loss / self.args.gradient_accumulation_steps

            loss.backward()

        time_taken = time.time() - start_time
        print(
            f"Rank {self.global_rank} time taken for training_step {self.current_step}: {time_taken:.2f} seconds"
        )

        if enable_profile:
            trace_path = f"{self.torch_profile_dir}/trace_rank_{self.global_rank}_step_{self.current_step}.json.gz"
            print(f"Rank {self.global_rank} exporting torch profile to {trace_path}")
            prof.export_chrome_trace(trace_path)

            from pathlib import Path
            snapshot_path = f"{self.memory_profile_dir}/memory_snapshot_rank_{self.global_rank}_step_{self.current_step}.pickle"
            print(f"Rank {self.global_rank} dumping memory snapshot to {snapshot_path}")
            torch.cuda.memory._dump_snapshot(snapshot_path)

        self.current_step += 1

        if self.benchmark_time:
            if self.state.global_step % 100 == 0:
                if self.step_timer is not None:
                    elapsed_time = time.time() - self.step_timer
                    self.all_times.append(elapsed_time)
                    self.curr_trial += 1
                self.step_timer = time.time()
            if self.curr_trial >= self.num_trials:
                exit(0)

        # After torch.compile CUDA Graph capture (first few steps), the CUDA
        # allocator holds large temporary blocks from compilation. Release them
        # so that clip_grad_norm_ (called right after by HF Trainer) can
        # allocate NCCL communication buffers without OOM.
        torch.cuda.empty_cache()

        from groot.vla.experiment.experiment import ForceRestart
        if self.state.global_step % self.state.save_steps == 1:
            if self.restart_max_seconds > 0:
                import time as _time
                cur_time = _time.time()
                if (cur_time - self.start_time) > self.restart_max_seconds:
                    raise ForceRestart(f"Exceeded time limit {self.restart_max_seconds} seconds")

        return loss.detach()

    def _maybe_log_save_evaluate(self, tr_loss, grad_norm, *args, **kwargs):
        # clip_grad_norm_ clips correctly, but returns a partial DTensor norm.
        # Materialize the global scalar before Trainer logs it with .item().
        if (
            self.control.should_log
            and self.state.global_step > self._globalstep_last_logged
            and hasattr(grad_norm, "full_tensor")
        ):
            grad_norm = grad_norm.full_tensor()
        return super()._maybe_log_save_evaluate(tr_loss, grad_norm, *args, **kwargs)

    # ------------------------------------------------------------------
    # 3. Load model weights from checkpoint (FSDP2-compatible)
    # ------------------------------------------------------------------
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        """Load model weights into an FSDP2-wrapped model.

        Prefers the DCP sharded checkpoint written by ``save_model``; falls
        back to full safetensors so checkpoints converted from DeepSpeed (and
        older FSDP2 checkpoints) still resume.
        """
        if model is None:
            model = self.model

        if not isinstance(model, FSDPModule):
            return super()._load_from_checkpoint(resume_from_checkpoint, model)

        if has_sharded_checkpoint(resume_from_checkpoint, MODEL_DCP_DIR):
            load_sharded_model(model, resume_from_checkpoint)
            logger.info("[FSDP2] Model weights loaded from %s/%s",
                        resume_from_checkpoint, MODEL_DCP_DIR)
            return

        import json
        import gc
        from safetensors.torch import load_file

        idx_path = os.path.join(resume_from_checkpoint, "model.safetensors.index.json")
        single_path = os.path.join(resume_from_checkpoint, "model.safetensors")

        if os.path.isfile(idx_path):
            with open(idx_path) as f:
                index = json.load(f)
            state_dict = {}
            for shard_file in sorted(set(index["weight_map"].values())):
                shard_path = os.path.join(resume_from_checkpoint, shard_file)
                logger.info("[FSDP2] Loading shard: %s", shard_file)
                state_dict.update(load_file(shard_path))
        elif os.path.isfile(single_path):
            state_dict = load_file(single_path)
        else:
            logger.warning(
                "[FSDP2] No safetensors found in %s — skipping model weight loading",
                resume_from_checkpoint,
            )
            return

        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
            set_model_state_dict,
        )

        # Fix shape mismatches from promote_scalar_params_to_1d:
        # FSDP2 requires 0-d params to be 1-d, but checkpoint may have 0-d.
        model_sd = {n: p for n, p in model.named_parameters()}
        dropped = []
        for key in list(state_dict.keys()):
            if key in model_sd:
                ckpt_shape = state_dict[key].shape
                model_shape = model_sd[key].shape
                if ckpt_shape != model_shape:
                    if ckpt_shape == torch.Size([]) and model_shape == torch.Size([1]):
                        state_dict[key] = state_dict[key].unsqueeze(0)
                        logger.info("[FSDP2] Reshaped %s: %s → %s", key, ckpt_shape, model_shape)
                    else:
                        logger.warning(
                            "[FSDP2] Shape mismatch for %s: ckpt=%s model=%s — skipping",
                            key, ckpt_shape, model_shape,
                        )
                        dropped.append(key)
                        del state_dict[key]

        # set_model_state_dict mutates state_dict, so snapshot the key sets now.
        expected = set(get_model_state_dict(model).keys())
        provided = set(state_dict.keys())

        logger.info("[FSDP2] Loading %d keys into FSDP2 model via DCP", len(state_dict))
        set_model_state_dict(
            model=model,
            model_state_dict=state_dict,
            options=StateDictOptions(full_state_dict=True, strict=False),
        )
        self._check_loaded_keys(
            missing=sorted(expected - provided - set(dropped)),
            unexpected=sorted(provided - expected),
            checkpoint=resume_from_checkpoint,
        )
        del state_dict
        gc.collect()
        torch.cuda.empty_cache()
        mem_gb = torch.cuda.memory_allocated() / 1e9
        print(f"[FSDP2] Model weights loaded from {resume_from_checkpoint} | GPU mem after empty_cache: {mem_gb:.2f} GB")

    @staticmethod
    def _check_loaded_keys(missing, unexpected, checkpoint):
        """Fail loudly when a resume silently leaves parameters uninitialised.

        ``set_model_state_dict`` has to run with ``strict=False`` because the
        0-d/1-d scalar promotion legitimately drops a handful of keys.  Its
        ``_IncompatibleKeys`` return value cannot be used for this check: in the
        ``full_state_dict`` path torch backfills every absent key with the
        model's current in-memory value before calling ``load_state_dict``, so
        naming drift would report nothing and quietly train from partially
        random weights.  Hence the key sets are compared by hand.
        """
        if unexpected:
            logger.warning("[FSDP2] %d checkpoint keys not present in the model, e.g. %s",
                           len(unexpected), unexpected[:5])
        if not missing:
            logger.info("[FSDP2] All model keys resolved against %s", checkpoint)
            return

        message = (
            f"[FSDP2] {len(missing)} parameters were not found in {checkpoint} and would "
            f"keep their freshly initialised values, e.g. {missing[:10]}. "
            "Set FSDP2_ALLOW_MISSING_KEYS=1 to resume anyway."
        )
        if os.environ.get("FSDP2_ALLOW_MISSING_KEYS", "0") == "1":
            logger.warning(message)
        else:
            raise RuntimeError(message)

    # ------------------------------------------------------------------
    # 4. Load optimizer & scheduler from checkpoint (FSDP2-compatible)
    # ------------------------------------------------------------------
    def _load_optimizer_and_scheduler(self, checkpoint):
        """Load optimizer and scheduler for FSDP2 models.

        Standard Trainer.load_state_dict doesn't work with FSDP2 because
        parameters are DTensors. We use DCP's set_optimizer_state_dict to
        scatter the full optimizer state across FSDP2 shards.
        """
        if checkpoint is None:
            return

        optim_path = os.path.join(checkpoint, OPTIMIZER_NAME)
        sched_path = os.path.join(checkpoint, SCHEDULER_NAME)

        if not isinstance(self.model, FSDPModule):
            return super()._load_optimizer_and_scheduler(checkpoint)

        if has_sharded_checkpoint(checkpoint, OPTIM_DCP_DIR):
            load_sharded_optimizer(self.model, self.optimizer, checkpoint)
            logger.info("[FSDP2] Optimizer state loaded from %s/%s", checkpoint, OPTIM_DCP_DIR)
        elif os.path.isfile(optim_path):
            logger.info("[FSDP2] Loading optimizer state from %s", optim_path)
            # mmap keeps the ~120 GB file out of anonymous memory: with 8 ranks
            # per node a plain torch.load would need ~1 TB of RAM per node.
            full_osd = torch.load(optim_path, map_location="cpu", mmap=True, weights_only=False)

            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                set_optimizer_state_dict,
            )

            # Fix shape mismatches from promote_scalar_params_to_1d:
            # Optimizer buffers (exp_avg, exp_avg_sq) mirror param shapes,
            # so 0-d checkpoint tensors must be promoted to 1-d to match.
            model_sd = {n: p for n, p in self.model.named_parameters()}
            osd_state = full_osd.get("state", {})
            for fqn, param_state in osd_state.items():
                if fqn in model_sd and model_sd[fqn].shape == torch.Size([1]):
                    for buf_key in ("exp_avg", "exp_avg_sq"):
                        if buf_key in param_state and param_state[buf_key].shape == torch.Size([]):
                            param_state[buf_key] = param_state[buf_key].unsqueeze(0)

            set_optimizer_state_dict(
                model=self.model,
                optimizers=self.optimizer,
                optim_state_dict=full_osd,
                options=StateDictOptions(full_state_dict=True),
            )
            del full_osd
            import gc as _gc
            _gc.collect()
            torch.cuda.empty_cache()
            mem_gb = torch.cuda.memory_allocated() / 1e9
            print(f"[FSDP2] Optimizer state loaded | GPU mem after empty_cache: {mem_gb:.2f} GB")
        else:
            logger.warning("[FSDP2] No optimizer.pt found at %s — optimizer starts fresh", checkpoint)

        if os.path.isfile(sched_path):
            with warnings.catch_warnings(record=True):
                self.lr_scheduler.load_state_dict(
                    torch.load(sched_path, weights_only=True)
                )
            logger.info("[FSDP2] LR scheduler state loaded from %s", sched_path)

    # ------------------------------------------------------------------
    # 5. Save optimizer & scheduler (FSDP2-compatible)
    # ------------------------------------------------------------------
    def _save_optimizer_and_scheduler(self, output_dir):
        """Save optimizer and scheduler for FSDP2 models.

        In sharded mode every rank writes its own shard in parallel, so no
        all-gather and no 120 GB single-writer ``torch.save``.
        """
        if not isinstance(self.model, FSDPModule):
            return super()._save_optimizer_and_scheduler(output_dir)

        import torch.distributed as dist

        os.makedirs(output_dir, exist_ok=True)
        is_rank_zero = int(os.environ.get("RANK", "0")) == 0

        if self.fsdp2_strategy.sharded_checkpoint:
            save_sharded_optimizer(self.model, self.optimizer, output_dir)
            logger.info("[FSDP2] Optimizer shards saved to %s/%s", output_dir, OPTIM_DCP_DIR)
        else:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_optimizer_state_dict,
            )

            # Collective: all ranks must call this.
            logger.info("[FSDP2] Gathering optimizer state for checkpoint…")
            full_osd = get_optimizer_state_dict(
                model=self.model,
                optimizers=self.optimizer,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )
            if is_rank_zero:
                torch.save(full_osd, os.path.join(output_dir, OPTIMIZER_NAME))
            del full_osd

        if is_rank_zero:
            torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, SCHEDULER_NAME))
            logger.info("[FSDP2] Scheduler saved to %s", output_dir)

        if dist.is_initialized():
            dist.barrier()

    # ------------------------------------------------------------------
    # 6. Save model: FSDP2-compatible checkpoint
    # ------------------------------------------------------------------
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        if output_dir is None:
            output_dir = self.args.output_dir

        if not isinstance(self.model, FSDPModule):
            return super().save_model(output_dir, _internal_call=_internal_call)

        import torch.distributed as dist

        os.makedirs(output_dir, exist_ok=True)
        save_lora_only = bool(getattr(self, "base_cfg", None) and self.base_cfg.save_lora_only)

        if self.fsdp2_strategy.sharded_checkpoint:
            save_sharded_model(self.model, output_dir)
            logger.info("[FSDP2] Model shards saved to %s/%s", output_dir, MODEL_DCP_DIR)
            if int(os.environ.get("RANK", "0")) == 0:
                self._save_export_metadata(output_dir)
            if save_lora_only:
                logger.warning(
                    "[FSDP2] save_lora_only cannot be expressed in a sharded checkpoint; "
                    "%s holds every parameter and the filtered weights are written as "
                    "safetensors alongside it.", MODEL_DCP_DIR,
                )

        # HuggingFace-format export needs the unsharded weights, which costs a
        # full all-gather. Skip it for periodic checkpoints unless asked; use
        # scripts/tools/export_fsdp2_dcp_to_hf.py to convert offline.
        if (self.fsdp2_strategy.save_hf_safetensors or save_lora_only
                or not self.fsdp2_strategy.sharded_checkpoint):
            self._save_hf_safetensors(output_dir)

        if dist.is_initialized():
            dist.barrier()

    def _save_export_metadata(self, output_dir: str):
        """Write what an offline DCP → HuggingFace export needs.

        A sharded checkpoint contains only tensors, so ``config.json`` and the
        list of scalar parameters that ``promote_scalar_params_to_1d`` reshaped
        have to be recorded next to it.
        """
        import json

        unwrapped = self.accelerator.unwrap_model(self.model)
        config = getattr(unwrapped, "config", None)
        if config is not None:
            config.save_pretrained(output_dir)

        promoted = sorted(getattr(self.model, "_promoted_scalar_params", set()))
        with open(os.path.join(output_dir, "fsdp2_export_meta.json"), "w") as f:
            json.dump({"promoted_scalar_params": promoted}, f, indent=2)

    def _save_hf_safetensors(self, output_dir: str):
        """All-gather the parameters and write them via ``save_pretrained``."""
        # get_fsdp2_full_state_dict is a collective — ALL ranks must call it.
        logger.info("[FSDP2] Gathering full state dict for HuggingFace export…")
        state_dict = get_fsdp2_full_state_dict(self.model, offload_to_cpu=True)

        if int(os.environ.get("RANK", "0")) != 0:
            return

        if getattr(self, "base_cfg", None) and self.base_cfg.save_lora_only:
            train_keys = {k for k, v in self.model.named_parameters() if v.requires_grad}
            state_dict = {k: v for k, v in state_dict.items() if k in train_keys}

        # Undo promote_scalar_params_to_1d: squeeze [1] → [] so
        # saved checkpoints are compatible with inference (no FSDP2).
        promoted = getattr(self.model, "_promoted_scalar_params", set())
        for key in promoted:
            if key in state_dict and state_dict[key].shape == torch.Size([1]):
                state_dict[key] = state_dict[key].squeeze(0)

        unwrapped = self.accelerator.unwrap_model(self.model)
        unwrapped.save_pretrained(output_dir, state_dict=state_dict)
        logger.info("[FSDP2] HuggingFace checkpoint saved to %s", output_dir)
