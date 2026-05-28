"""FSDP2-aware VLATrainer.

Inherits from VLATrainer but overrides the distribution-related methods so
the model (already wrapped with ``fully_shard``) goes through HuggingFace
Trainer's loop without re-wrapping or DeepSpeed-specific code.
"""

import contextlib
import logging
import os
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import TrainerCallback

from groot.vla.experiment.experiment import VLATrainer
from groot.vla.training.fsdp2_strategy import FSDP2Strategy
from groot.vla.training.fsdp_utils import FSDPModule, get_fsdp2_full_state_dict

logger = logging.getLogger(__name__)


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
    3. Grad clipping — use FSDP2-aware cross-rank norm
    4. ``save_model`` — FSDP2 state dict export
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
            # replays hit stale graph outputs. (cf. RLinf DreamZeroPolicy.sft_forward)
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

        from groot.vla.experiment.experiment import ForceRestart
        if self.state.global_step % self.state.save_steps == 1:
            if self.restart_max_seconds > 0:
                import time as _time
                cur_time = _time.time()
                if (cur_time - self.start_time) > self.restart_max_seconds:
                    raise ForceRestart(f"Exceeded time limit {self.restart_max_seconds} seconds")

        return loss.detach()

    # ------------------------------------------------------------------
    # 3. Save model: FSDP2-compatible checkpoint
    # ------------------------------------------------------------------
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        if output_dir is None:
            output_dir = self.args.output_dir

        if isinstance(self.model, FSDPModule):
            import torch.distributed as dist

            # get_fsdp2_full_state_dict is a collective — ALL ranks must call it.
            logger.info("[FSDP2] Gathering full state dict for checkpoint…")
            state_dict = get_fsdp2_full_state_dict(self.model, offload_to_cpu=True)

            is_rank_zero = int(os.environ.get("RANK", "0")) == 0

            if is_rank_zero:
                os.makedirs(output_dir, exist_ok=True)

                if getattr(self, "base_cfg", None) and self.base_cfg.save_lora_only:
                    train_keys = {k for k, v in self.model.named_parameters() if v.requires_grad}
                    state_dict = {k: v for k, v in state_dict.items() if k in train_keys}

                unwrapped = self.accelerator.unwrap_model(self.model)
                unwrapped.save_pretrained(output_dir, state_dict=state_dict)
                logger.info("[FSDP2] Checkpoint saved to %s", output_dir)

            if dist.is_initialized():
                dist.barrier()
        else:
            super().save_model(output_dir, _internal_call=_internal_call)
