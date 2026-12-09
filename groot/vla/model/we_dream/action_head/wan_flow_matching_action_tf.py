from dataclasses import dataclass, field
import logging
import time
from typing import TypeAlias, cast
import os

from accelerate import load_checkpoint_and_dispatch

from einops import rearrange
from hydra.utils import instantiate
from peft import LoraConfig, get_peft_model
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from safetensors.torch import load_file
import json
from huggingface_hub import hf_hub_download
from groot.vla.common.utils import cprint
import random


logger = logging.getLogger(__name__)


def _patch_triton_sm120() -> None:
    """Backport triton PR #9734: never emit ``sm_120a`` for consumer Blackwell.

    triton's ``sm_arch_from_capability`` appends an "a" suffix for every
    capability >= 90. Consumer Blackwell (RTX 5090, sm_120) has no "a" variant,
    and the "a" arch makes ptxas emit tensor-memory (tcgen05) instructions the
    hardware lacks -> non-deterministic SIGSEGV inside any triton kernel during
    ``torch.compile`` warmup. Still shipped broken in triton 3.4 (torch 2.8) and
    3.6 (torch 2.11), so we monkeypatch at import (idempotent; a no-op once the
    installed triton carries the fix). Runs before any ``torch.compile``.
    """
    try:
        from triton.backends.nvidia import compiler as _tc
    except Exception:
        return
    orig = getattr(_tc, "sm_arch_from_capability", None)
    if orig is None or getattr(orig, "_sm120_patched", False) or orig(120) == "sm_120":
        return

    def sm_arch_from_capability(capability: int):
        suffix = "a" if capability >= 90 and capability != 120 else ""
        return f"sm_{capability}{suffix}"

    sm_arch_from_capability._sm120_patched = True
    _tc.sm_arch_from_capability = sm_arch_from_capability


_patch_triton_sm120()

WAN_HF_REPO_ID = "Wan-AI/Wan2.1-I2V-14B-480P"


def hf_download(filename: str) -> str:
    """Download a file from the Wan2.1-I2V-14B-480P HuggingFace repo to HF cache."""
    path = hf_hub_download(repo_id=WAN_HF_REPO_ID, filename=filename)
    return path


def ensure_file(path: str | None, hf_filename: str) -> str:
    """Return a valid local path: use `path` if it exists, otherwise download from HuggingFace."""
    if path is not None and os.path.exists(path):
        return path
    return hf_download(hf_filename)

from torch.distributions import Beta
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torchvision.transforms import v2
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from groot.vla.model.n1_5.action_head.base_action_head import ActionHead
from groot.vla.model.we_dream.modules.flow_match_scheduler import FlowMatchScheduler
from groot.vla.model.we_dream.modules.vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear
from groot.vla.model.we_dream.modules.wan_video_text_encoder import T5RelativeEmbedding, T5LayerNorm
from groot.vla.model.we_dream.modules.flow_unipc_multistep_scheduler import FlowUniPCMultistepScheduler


# A per-layer KV cache entry is either a bf16 tensor [2,B,S,H,D] or, when fp8 is
# enabled, a (fp8 data, per-head scale) tuple. Caches are held as lists of these.
KVCacheType: TypeAlias = "list[torch.Tensor | tuple[torch.Tensor, torch.Tensor]]"

@dataclass
class WANPolicyHeadConfig(PretrainedConfig):
    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    model_dtype: str = field(default="float32", metadata={"help": "Model data type."})
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )
    backbone_embedding_dim: int = field(
        default=1536, metadata={"help": "Backbone embedding channel dimension."}
    )
    tiled: bool = field(default=True, metadata={"help": "Whether to use tiled input."})
    tile_size_height: int = field(default=34, metadata={"help": "Tile size height."})
    tile_size_width: int = field(default=34, metadata={"help": "Tile size width."})
    tile_stride_height: int = field(default=18, metadata={"help": "Tile stride height."})
    tile_stride_width: int = field(default=16, metadata={"help": "Tile stride width."})
    num_frame_per_block: int = field(default=1, metadata={"help": "Number of frames per block."})

    lora_rank: int = field(default=4, metadata={"help": "LoRA rank."})
    lora_alpha: int = field(default=4, metadata={"help": "LoRA alpha."})
    lora_target_modules: str = field(default="q,k,v,o,ffn.0,ffn.2")
    init_lora_weights: str = field(default="kaiming", metadata={"help": "LoRA initialization method."})
    train_architecture: str= field(default="lora", metadata={"help": "Train architecture."})
    skip_component_loading: bool = field(default=False, metadata={"help": "Skip loading individual component weights (used when loading from full pretrained model)."})
    meta_init: bool = field(default=False, metadata={"help": "Skip all weight loading in __init__ (T5/CLIP/VAE included); weights are assigned later from a prequantized snapshot (VLA.from_prequantized)."})

    use_gradient_checkpointing: bool = field(default=True, metadata={"help": "Whether to use gradient checkpointing."})
    qformer_cfg: dict = field(default=None, metadata={"help": "Qformer configuration."})
    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    # High noise emphasis for BASE (coupled) training - applies Beta distribution to BOTH video and action together
    use_high_noise_emphasis: bool = field(
        default=False, metadata={"help": "Use Beta distribution for noise sampling (biases BOTH video and action towards high noise levels together)."}
    )
    high_noise_beta_alpha: float = field(
        default=3.0, metadata={"help": "Beta alpha for high noise emphasis. Beta(3,1): mean=0.75, Beta(5,1): mean=0.83. Higher = more high noise bias."}
    )
    # Decoupled noise sampling config for training-inference alignment
    # When enabled: video uses Beta(alpha,beta) biased towards high noise, action uses independent uniform
    decouple_video_action_noise: bool = field(
        default=False, metadata={"help": "Decouple video/action noise: video uses Beta distribution (high noise bias), action uses independent uniform."}
    )
    video_noise_beta_alpha: float = field(
        default=3.0, metadata={"help": "Beta alpha for video noise. Beta(3,1): mean=0.75, Beta(5,1): mean=0.83. Higher alpha = more bias to high noise."}
    )
    video_noise_beta_beta: float = field(
        default=1.0, metadata={"help": "Beta beta for video noise. Keep at 1.0."}
    )
    # Decoupled inference config - allows video to stay noisy while action fully denoises
    decouple_inference_noise: bool = field(
        default=False, metadata={"help": "Use decoupled noise schedules during inference (video stays noisy, action fully denoises)."}
    )
    video_inference_final_noise: float = field(
        default=0.8, metadata={"help": "Final noise level for video during decoupled inference (0.0-1.0). E.g., 0.8 means video ends at 80% noise."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)
    defer_lora_injection: bool = field(default=False, metadata={"help": "Defer LoRA injection until after loading pretrained weights."})

    action_attend_video_ratio: float = field(
        default=1.0,
        metadata={"help": "Probability that action attends to noisy video during training. "
                  "1.0 = always attend (default/original behavior), "
                  "0.0 = never attend, "
                  "0.5 = 50% of samples attend to video."},
    )

    vl_self_attention_cfg: dict = field(default=None)
    text_encoder_cfg: dict = field(default=None)
    image_encoder_cfg: dict = field(default=None)
    vae_cfg: dict = field(default=None)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


class WANPolicyHead(ActionHead):
    config_class = WANPolicyHeadConfig
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: WANPolicyHeadConfig,
    ):
        super().__init__()
        self.tiled = config.tiled
        self.tile_size_height = config.tile_size_height
        self.tile_size_width = config.tile_size_width
        self.tile_stride_height = config.tile_stride_height
        self.tile_stride_width = config.tile_stride_width
        self.num_frame_per_block = config.num_frame_per_block
        self.hidden_size = config.hidden_size
        self.num_frames = config.num_frames
        self.text_encoder = instantiate(config.text_encoder_cfg) # groot.vla.model.we_dream.modules.wan_video_text_encoder.WanTextEncoder
        self.image_encoder = instantiate(config.image_encoder_cfg) # groot.vla.model.we_dream.modules.wan_video_image_encoder.WanImageEncoder
        self.vae = instantiate(config.vae_cfg) # groot.vla.model.we_dream.modules.wan_video_vae.WanVideoVAE
        # ZeRO-3 recursively attaches pre/post-forward hooks to every submodule for
        # parameter all-gather/re-shard. The VAE encoder uses a stateful feat_cache
        # indexed by feat_idx that must be accessed in strict sequential order across
        # CausalConv3d layers. ZeRO-3's per-submodule hooks corrupt this ordering.
        # Marking as leaf tells ZeRO-3 to gather all VAE params atomically before
        # the VAE forward and release after, without any intra-module hooks.
        self.vae._z3_leaf = True
        self.text_encoder._z3_leaf = True
        self.image_encoder._z3_leaf = True
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.model_names = ['text_encoder']

        self.num_inference_steps = 16 
        self.seed = 1140
        self.cfg_scale = 5.0
        self.denoising_strength = 1.0
        self.sigma_shift = 5.0
        self.kv_cache1: KVCacheType | None = None
        self.kv_cache_neg: KVCacheType | None = None
        self.crossattn_cache: KVCacheType | None = None
        self.crossattn_cache_neg: KVCacheType | None = None
        # Store self-attention KV cache in fp8 (per-head scale) to save VRAM.
        # Toggled by sim_policy before compile; when False the cache stays bf16.
        self.fp8_kv_cache = False

        self.global_step = 0
        self.max_steps = 0
        self.lora_rank = config.lora_rank
        self.lora_alpha = config.lora_alpha
        self.lora_target_modules = config.lora_target_modules
        self.init_lora_weights = config.init_lora_weights
        self.train_architecture = config.train_architecture
        self.clip_feas = None
        self.ys = None
        self.current_start_frame = 0
        self.language = None
        # Cached text embedding for the stride-1 RTC path. The prompt is fixed for an
        # episode and the model caches cross-attn K/V after the first forward, so we
        # only re-run the (heavy) umT5-xxl text encoder when the prompt actually changes.
        self._cached_prompt_embs = None
        self._history_buffer = []  # [(raw_last_frame, vae_latent), ...] for KV replay

        self.ip_rank = 0
        self.ip_size = 1
        self.ip_group = None
        
        self._device = "cuda"
        self.dynamic_cache_schedule = os.getenv("DYNAMIC_CACHE_SCHEDULE", "False").lower() == "true"

        # ---- Real-Time Chunking (RTC) inference state ----
        # Previous chunk's *normalized* action prediction, kept in the model so we never
        # have to (un)normalize prev_actions across the wire. Reset per new sequence.
        self._rtc_prev_action_norm: torch.Tensor | None = None
        # The KV/RoPE block start frame used by the last COMMIT step. Non-commit RTC steps
        # reuse this so they never generate at an out-of-window position (Option C).
        self._rtc_last_block_start: int = 1
        # Alternative KV scheme: stride-1 (write ONE observed latent per RTC step instead of
        # Option-C's stride-2 commit-every-2-steps). Toggled by env; keeps the C path intact.
        self.rtc_stride1 = os.getenv("RTC_STRIDE1", "0").lower() in ("1", "true")


        num_dit_steps = 8
        if os.getenv("NUM_DIT_STEPS") is not None:
            num_dit_steps = int(os.getenv("NUM_DIT_STEPS"))
        if num_dit_steps == 4:
            # 4 DiT computes across the 16-step UniPC schedule (indices 0,1,7,12).
            # Front-load two to establish the trajectory, then two spread out; the
            # remaining scheduler steps reuse the last computed velocity. Heuristic
            # placement -- tune if 4-step quality regresses.
            self.dit_step_mask = [True, True, False, False, False, False, False, True, False, False, False, False, True, False, False, False]
        elif num_dit_steps == 5:
            self.dit_step_mask = [True, True, True, False, False, False, False, True, False, False, False, False, True, False, False, False]
        elif num_dit_steps == 6:
            self.dit_step_mask = [True, True, False, False, False, True, False, False, False, False, True, False, False, False, True, True]
        elif num_dit_steps == 7:
            self.dit_step_mask = [True, True, True, False, False, False, True, False, False, False, True, False, False, False, True, True]
        elif num_dit_steps == 8:
            self.dit_step_mask = [True, True, True, False, False, False, True, False, False, False, True, False, False, True, True, True]
        else:
            self.dit_step_mask = [True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]
        assert self.dit_step_mask[0] == True, "first step must be True"

        self.normalize_video = v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])


        self.use_gradient_checkpointing = config.use_gradient_checkpointing
        if self.training:
            self.scheduler.set_timesteps(1000, training=True)
        
        
        self.input_embedding_dim = config.input_embedding_dim

        self.cpu_offload = False

        self.model = instantiate(config.diffusion_model_cfg) # groot.vla.model.we_dream.modules.wan_video_dit_action_casual_chunk.CausalWanModel
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        
        if not config.meta_init:
            text_enc_path = ensure_file(
                self.text_encoder.text_encoder_pretrained_path,
                "models_t5_umt5-xxl-enc-bf16.pth",
            )
            self.text_encoder.load_state_dict(torch.load(text_enc_path, map_location='cpu'))

            img_enc_path = ensure_file(
                self.image_encoder.image_encoder_pretrained_path,
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
            )
            self.image_encoder.model.load_state_dict(torch.load(img_enc_path, map_location='cpu'), strict=False)

            vae_path = ensure_file(
                self.vae.vae_pretrained_path,
                "Wan2.1_VAE.pth",
            )
            self.vae.model.load_state_dict(torch.load(vae_path, map_location='cpu'))

        if not config.skip_component_loading:
            dit_dir = self.model.diffusion_model_pretrained_path
            if dit_dir is None or not os.path.isdir(dit_dir):
                index_path = hf_hub_download(repo_id=WAN_HF_REPO_ID, filename="diffusion_pytorch_model.safetensors.index.json")
                dit_dir = os.path.dirname(index_path)
                with open(index_path, 'r') as f:
                    index = json.load(f)
                for shard_file in set(index["weight_map"].values()):
                    hf_hub_download(repo_id=WAN_HF_REPO_ID, filename=shard_file)

            if dit_dir is not None:
                safetensors_path = os.path.join(dit_dir, "diffusion_pytorch_model.safetensors")
                safetensors_index_path = os.path.join(dit_dir, "diffusion_pytorch_model.safetensors.index.json")
                state_dict = {}

                if os.path.exists(safetensors_index_path):
                    # Handle sharded safetensors
                    print(f"Loading sharded safetensors using index: {safetensors_index_path}")

                    with open(safetensors_index_path, 'r') as f:
                        index = json.load(f)

                    # Load each shard
                    for shard_file in set(index["weight_map"].values()):
                        shard_path = os.path.join(dit_dir, shard_file)
                        print(f"Loading shard: {shard_path}")
                        shard_state_dict = load_file(shard_path)
                        state_dict.update(shard_state_dict)

                elif os.path.exists(safetensors_path):
                    # Handle single safetensors file
                    print(f"Loading weights from safetensors: {safetensors_path}")
                    state_dict = load_file(safetensors_path)

                else:
                    raise ValueError(f"No safetensors file found at {safetensors_path} or {safetensors_index_path}")

                missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)

                if missing_keys:
                    print(f"Missing keys when loading pretrained weights: {missing_keys}")
                if unexpected_keys:
                    print(f"Unexpected keys when loading pretrained weights: {unexpected_keys}")

                print("Successfully loaded pretrained weights")
        else:
            print("Skipping individual component loading (loading from full pretrained model)")
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        # Video noise Beta distribution (biased towards high noise levels when enabled)
        self.video_beta_dist = Beta(config.video_noise_beta_alpha, config.video_noise_beta_beta)
        # High noise emphasis Beta distribution for coupled training (applies to both video and action)
        self.high_noise_beta_dist = Beta(config.high_noise_beta_alpha, 1.0)
        # self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config
        self._noise_logged = False
        self.defer_lora_injection = config.defer_lora_injection
        print("defer_lora_injection@@", self.defer_lora_injection)
        self.set_trainable_parameters(config.tune_projector, config.tune_diffusion_model)
        # When True, lazy_joint_video_action skips video denoising entirely and
        # only returns action predictions. Requires action_attend_to_noisy_video=False
        # on the underlying CausalWanModel so action quality is not degraded.
        self.action_only_inference: bool = False
        self.action_attend_to_noisy_video: bool = True

    def set_trainable_parameters(self, tune_projector: bool, tune_diffusion_model: bool):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        for p in self.parameters():
            p.requires_grad = True
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        print(f"Tune action head projector: {self.tune_projector}")
        print(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        # Check if any parameters are still trainable. If not, print a warning.
        if not tune_projector and not tune_diffusion_model:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    print(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            print("Warning: No action head trainable parameters found.")

        if self.train_architecture == "lora" and not self.defer_lora_injection:
            print("Adding LoRA to model")
            for p in self.parameters():
                p.requires_grad = False
            self.model = self.add_lora_to_model(
                self.model,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_target_modules=self.lora_target_modules,
                init_lora_weights=self.init_lora_weights,
            )
            self.model.state_encoder.requires_grad_(True)
            self.model.action_encoder.requires_grad_(True)
            self.model.action_decoder.requires_grad_(True)
        elif self.train_architecture == "lora" and self.defer_lora_injection:
            print("Deferring LoRA injection until after pretrained weights are loaded")
        else:
            self.print_trainable_params()

        self.text_encoder.requires_grad_(False)
        self.image_encoder.requires_grad_(False)
        self.vae.requires_grad_(False)
        if not self.defer_lora_injection:
            self.print_trainable_params()


    def print_trainable_params(self):
        """Print trainable parameters of the diffusion model."""
        trainable_params = []
        total_params = 0
        trainable_total = 0
        
        for name, param in self.model.named_parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params.append(name)
                trainable_total += param.numel()
                
        print(f"Total parameters in diffusion model: {total_params:,}")
        print(f"Trainable parameters in diffusion model: {trainable_total:,}")
        # print(trainable_params)


    def inject_lora_after_loading(self):
        """
        Inject LoRA adapters after pretrained weights have been loaded.
        This should be called when defer_lora_injection=True.
        """
        if self.train_architecture == "lora":
            print("Injecting LoRA after loading pretrained weights")
            for p in self.parameters():
                p.requires_grad = False
            self.model = self.add_lora_to_model(
                self.model,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_target_modules=self.lora_target_modules,
                init_lora_weights=self.init_lora_weights,
            )
            self.model.state_encoder.requires_grad_(True)
            self.model.action_encoder.requires_grad_(True)
            self.model.action_decoder.requires_grad_(True)
            # self.model.registers.requires_grad_(True)
            # self.model.time_modality_projection.requires_grad_(True)
            
            self.text_encoder.requires_grad_(False)
            self.image_encoder.requires_grad_(False)
            self.vae.requires_grad_(False)
            self.print_trainable_params()
        else:
            print("LoRA injection not needed (train_architecture != 'lora')")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_diffusion_model:
                self.model.eval()
            self.text_encoder.eval()
            self.image_encoder.eval()
            self.vae.eval()
    
    
    def enable_vram_management(self, num_persistent_param_in_dit=None):
        dtype = next(iter(self.text_encoder.parameters())).dtype
        enable_vram_management(
            self.text_encoder,
            module_map = {
                torch.nn.Linear: AutoWrappedLinear,
                torch.nn.Embedding: AutoWrappedModule,
                T5RelativeEmbedding: AutoWrappedModule,
                T5LayerNorm: AutoWrappedModule,
            },
            module_config = dict(
                offload_dtype=dtype,
                offload_device="cpu",
                onload_dtype=dtype,
                onload_device="cpu",
                computation_dtype=self.dtype,
                computation_device='cuda',
            ),
        )

        self.cpu_offload = True

    def load_models_to_device(self, loadmodel_names=[]):
        # only load models to device if cpu_offload is enabled
        if not self.cpu_offload:
            return
        # offload the unneeded models to cpu
        for model_name in self.model_names:
            if model_name not in loadmodel_names:
                model = getattr(self, model_name)
                if model is not None:
                    if hasattr(model, "vram_management_enabled") and model.vram_management_enabled:
                        print("offloadd")
                        for module in model.modules():
                            if hasattr(module, "offload"):
                                # print("offload", module)
                                module.offload()
                    else:
                        print("tocpu")
                        model.cpu()
        # load the needed models to device
        for model_name in loadmodel_names:
            model = getattr(self, model_name)
            if model is not None:
                if hasattr(model, "vram_management_enabled") and model.vram_management_enabled:
                    print("onload")
                    for module in model.modules():
                        if hasattr(module, "onload"):
                            # print("onload", module)
                            module.onload()
                else:
                    print("togpu")
                    model.to(self._device)
        # fresh the cuda cache
        torch.cuda.empty_cache()

    def _create_kv_caches(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        frame_seqlen: int,
    ) -> tuple[KVCacheType, KVCacheType]:
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1: KVCacheType = []
        kv_cache_neg: KVCacheType = []

        def _empty_entry():
            if self.fp8_kv_cache:
                # (data fp8 [2,B,0,H,D], scale [2,1,1,H,1]) — the self-attn module
                # re-quantizes the window each step, this just seeds an empty cache.
                data = torch.zeros([2, batch_size, 0, 40, 128], dtype=torch.float8_e4m3fn, device=device)
                scale = torch.ones([2, 1, 1, 40, 1], dtype=dtype, device=device)
                return (data, scale)
            return torch.zeros([2, batch_size, 0, 40, 128], dtype=dtype, device=device)

        for _ in range(self.model.num_layers):
            kv_cache1.append(_empty_entry())
            kv_cache_neg.append(_empty_entry())

        return kv_cache1, kv_cache_neg

    def _create_crossattn_caches(
        self, batch_size: int, dtype: torch.dtype, device: torch.device,
    ) -> tuple[KVCacheType, KVCacheType]:
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache: KVCacheType = []
        crossattn_cache_neg: KVCacheType = []

        for _ in range(self.model.num_layers):
            crossattn_cache.append(
                torch.zeros([2, batch_size, 512, 40, 128], dtype=dtype, device=device),
            )
            crossattn_cache_neg.append(
                torch.zeros([2, batch_size, 512, 40, 128], dtype=dtype, device=device),
            )

        return crossattn_cache, crossattn_cache_neg
        
    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def preprocess_image(self, image):
        image = (image * (2 / 255) - 1).permute(0, 1, 4, 2, 3)
        return image

    def encode_prompt(self, input_ids, attention_mask):
        seq_lens = attention_mask.gt(0).sum(dim=1).long()
        prompt_emb = self.text_encoder(input_ids, attention_mask)
        prompt_emb = prompt_emb.clone().to(dtype=torch.bfloat16)
        for i, v in enumerate(seq_lens):
            prompt_emb[:, v:] = 0
        return prompt_emb

    def _ensure_vae_on_device(self, ref_tensor):
        """Lazily move the VAE to the correct device/dtype on first use."""
        if not getattr(self, '_vae_device_ready', False):
            self.vae.to(device=ref_tensor.device, dtype=torch.bfloat16)
            self.vae.eval()
            self._vae_device_ready = True

    def encode_video(self, input_video, tiled=True, tile_size=(34, 34), tile_stride=(18, 16)):
        self._ensure_vae_on_device(input_video)
        with torch.no_grad():
            latents = self.vae.encode(input_video, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        return latents

    def encode_image(self, image, num_frames, height, width):
        with torch.amp.autocast(dtype=torch.bfloat16, device_type=torch.device(self._device).type):
            batch_size = image.shape[0]
            clip_context = self.image_encoder.encode_image(image)
            msk = torch.ones(batch_size, num_frames, height//8, width//8, device=self._device)
            msk[:, 1:] = 0
            msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
            msk = msk.view(batch_size, msk.shape[1] // 4, 4, height//8, width//8)
            msk = msk.transpose(1, 2)
            # mask shape is B * 4 * (1+(T-1)/4) * h/8 * w/8
            image_input = image.transpose(1, 2)
            image_zeros = torch.zeros(batch_size, 3, num_frames-1, height, width, dtype=torch.bfloat16, device=self._device)
            self._ensure_vae_on_device(image_input)
            with torch.no_grad():
                y = self.vae.encode(torch.concat([image_input, image_zeros], dim=2))
            new_image = y[:, :, 0:1]
            # y shape is B * 16 * (1+(T-1)/4) * h/8 * w/8
            y = torch.concat([msk, y], dim=1) # shape (B, 16+4, 9 ( for 33 frames), h/8, w/8)
        return clip_context, y, new_image
    
    def prepare_extra_input(self, latents=None):
        return {}

    def add_lora_to_model(self, model, lora_rank=4, lora_alpha=4, lora_target_modules="q,k,v,o,ffn.0,ffn.2", init_lora_weights="kaiming") -> nn.Module:
        # Add LoRA to UNet
        self.lora_alpha = lora_alpha
        if init_lora_weights == "kaiming":
            init_lora_weights = True

        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            init_lora_weights=init_lora_weights,
            target_modules=lora_target_modules.split(","),
        )
        model = get_peft_model(model, lora_config)
        for param in model.parameters():
            param.data = param.to(torch.float32)
        return model

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature, action_attend_to_noisy_video: bool | None = None) -> BatchFeature:
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        data = action_input 
        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id
        # print("embodiment_id", embodiment_id)
        has_real_action = action_input.has_real_action
        action_mask = action_input.action_mask

        state_features = action_input.state

        actions = action_input.action
        # assert the values of action is in between -1 and 1
        if actions.numel() > 0:
            assert actions.min() >= -1.0 and actions.max() <= 1.0, "actions must be in [-1,1] range"
        videos = data["images"]

        videos = rearrange(videos, "b t h w c -> b c t h w")
        print("videos", videos.shape)
        

        if videos.dtype == torch.uint8:
            videos = videos.float() / 255.0
            b, c, t, h, w = videos.shape
            videos = videos.permute(0, 2, 1, 3, 4)  # [b, t, c, h, w]
            videos = videos.reshape(b * t, c, h, w)
            videos = self.normalize_video(videos)
            videos = videos.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)  # back to [b, c, t, h, w]
            assert videos.min() >= -1.0 and videos.max() <= 1.0, "videos must be in [-1,1] range"
            videos = videos.to(dtype=self.dtype)
        else:
            assert False, "videos must be uint8"
        
        # shape of B * max_length * dim
        prompt_embs = self.encode_prompt(data["text"], data["text_attention_mask"]) # shape (B, 512, 4096)
        
        latents = self.encode_video(videos, self.tiled, (self.tile_size_height, self.tile_size_width), (self.tile_stride_height, self.tile_stride_width))

        print("latents shape", latents.shape, self.dtype) # shape (B, 16, T_latent(9 for 33 frames), H/8, W/8)
        _, _, num_frames, height, width = videos.shape
        image = videos[:, :, :1].transpose(1, 2)

        # clip_feas: first frame feature encoded by clip; 
        # ys: vae latent(first frame + zero padding) + mask, shape (B, 16+4, 9 ( for 33 frames), h/8, w/8)
        clip_feas, ys, _ = self.encode_image(image, num_frames, height, width)

        latents = latents.to(self._device)
        clip_feas = clip_feas.to(self._device)
        ys = ys.to(self._device) 
        prompt_embs = prompt_embs.to(self._device)
       
        # Loss
        noise = torch.randn_like(latents)

        # specific to autoregressive 
        noise = noise.transpose(1, 2)
        latents = latents.transpose(1, 2)
        
        # ============ VIDEO TIMESTEP SAMPLING ============
        if self.config.decouple_video_action_noise:
            # Decoupled mode: sample video from Beta distribution biased towards HIGH noise
            video_noise_ratio = self.video_beta_dist.sample([noise.shape[0], noise.shape[1]])
            timestep_id = ((1.0 - video_noise_ratio) * self.scheduler.num_train_timesteps).long()
            timestep_id = torch.clamp(timestep_id, 0, self.scheduler.num_train_timesteps - 1)
            noise_mode = "DECOUPLED"
        elif self.config.use_high_noise_emphasis:
            # High noise emphasis mode (coupled): BOTH video and action use Beta distribution
            noise_ratio = self.high_noise_beta_dist.sample([noise.shape[0], noise.shape[1]])
            timestep_id = ((1.0 - noise_ratio) * self.scheduler.num_train_timesteps).long()
            timestep_id = torch.clamp(timestep_id, 0, self.scheduler.num_train_timesteps - 1)
            noise_mode = "HIGH_NOISE_EMPHASIS"
        else:
            # Original: uniform sampling over full range
            timestep_id = torch.randint(0, self.scheduler.num_train_timesteps, (noise.shape[0], noise.shape[1])) # shape (B, T_latent)
            noise_mode = "STANDARD"
        
        # Use the same noise timestep for all latent frames within each block.
        timestep_id_block = timestep_id[:, 1:].reshape(
                    timestep_id.shape[0], -1, self.num_frame_per_block)
        timestep_id_block[:, :, 1:] = timestep_id_block[:, :, 0:1] # shape (B, num_real_blocks=4 (when 33 frames), num_frame_per_block=2)
        
        if actions.numel() > 0:
            noise_action = torch.randn_like(actions) # shape (B, 96=24*4, D)
            assert actions.shape[1] / (noise.shape[1]-1) == (self.model.num_action_per_block // self.num_frame_per_block), f"actions.shape, {actions.shape}, noise.shape, {noise.shape}, video.shape, {videos.shape}, latents.shape, {latents.shape}"
            assert (noise.shape[1]-1) / state_features.shape[1] == (self.num_frame_per_block // self.model.num_state_per_block), f"state_features.shape, {state_features.shape}, noise.shape, {noise.shape}, video.shape, {videos.shape}, latents.shape, {latents.shape}"
            
            # ============ ACTION TIMESTEP SAMPLING ============
            if self.config.decouple_video_action_noise:
                # Decoupled: sample action timestep independently with full range
                timestep_action_id = torch.randint(
                    0, 
                    self.scheduler.num_train_timesteps, 
                    (actions.shape[0], actions.shape[1])
                )
                action_mode = "INDEPENDENT"
            else:
                # Original coupled: action timestep derived from video timestep
                timestep_action_id = timestep_id_block.repeat(1, 1, actions.shape[1]//(noise.shape[1]-1)) # shape (B, num_real_blocks=4 (when 33 frames), 24)
                timestep_action_id = timestep_action_id.reshape(timestep_action_id.shape[0], -1) # shape (B, 4*24)
                action_mode = "COUPLED"
            
            # Log noise mode once
            if not self._noise_logged:
                video_mean = timestep_id.float().mean().item()
                action_mean = timestep_action_id.float().mean().item()
                if noise_mode == "DECOUPLED":
                    print(f"[NOISE] Mode={noise_mode} | Video: Beta({self.config.video_noise_beta_alpha},1) mean_t={video_mean:.0f} | Action: {action_mode} Uniform mean_t={action_mean:.0f}")
                elif noise_mode == "HIGH_NOISE_EMPHASIS":
                    print(f"[NOISE] Mode={noise_mode} | Video+Action: Beta({self.config.high_noise_beta_alpha},1) mean_t={video_mean:.0f} | Action: {action_mode}")
                else:
                    print(f"[NOISE] Mode={noise_mode} | Video+Action: Uniform mean_t={video_mean:.0f} | Action: {action_mode}")
                self._noise_logged = True
        else:
            noise_action = None
            timestep_action_id = None
            
        timestep_id_block = timestep_id_block.reshape(timestep_id_block.shape[0], -1) # shape (B, 4*2)
        timestep_id = torch.concat([timestep_id[:, :1], timestep_id_block], dim=1) # shape (B, 1+4*2)
        _, num_latent_frames, num_channels, height, width = noise.shape # shape (B, 9, 16, h/8, w/8)
        frame_seqlen = int(height * width / 4)
        seq_len = num_latent_frames * frame_seqlen

        timestep = self.scheduler.timesteps[timestep_id].to(self._device)
        noisy_latents = self.scheduler.add_noise(latents.flatten(0, 1), noise.flatten(0, 1), timestep.flatten(0, 1)).unflatten(0, (noise.shape[0], noise.shape[1]))
        training_target = self.scheduler.training_target(latents, noise, timestep).transpose(1, 2)
        
        if actions.numel() > 0:
            timestep_action = self.scheduler.timesteps[timestep_action_id].to(self._device)
            noisy_actions = self.scheduler.add_noise(
                actions.flatten(0, 1),
                noise_action.flatten(0, 1),
                timestep_action.flatten(0, 1),
            ).unflatten(0, (noise_action.shape[0], noise_action.shape[1]))
            training_target_action = self.scheduler.training_target(actions, noise_action, timestep_action)
        else:
            timestep_action = None
            noisy_actions = None
            training_target_action = None

        # Compute loss
        with torch.amp.autocast(dtype=torch.bfloat16, device_type=torch.device(self._device).type):
            if action_attend_to_noisy_video is None and self.config.action_attend_video_ratio < 1.0:
                
                # boqianli: Draw one route per forward and rank without consuming
                # the Torch/NumPy RNG streams used for diffusion noise.
                rand_prob = random.SystemRandom().random()
                action_attend_to_noisy_video = (rand_prob < self.config.action_attend_video_ratio)
                
                # Log the sampled route for debugging.
                if torch.distributed.is_initialized():
                    rank = torch.distributed.get_rank()
                else:
                    rank = 0
                print(f"\033[93m[Train - Rank {rank}] action_attend_to_noisy_video={action_attend_to_noisy_video} (prob: {rand_prob:.4f})\033[0m")


            _attn_flag = {}
            if action_attend_to_noisy_video is not None:
                _attn_flag["action_attend_to_noisy_video"] = action_attend_to_noisy_video

            if actions.numel() > 0:
                video_noise_pred, action_noise_pred = self.model(
                    noisy_latents.transpose(1, 2), timestep=timestep, clip_feature=clip_feas, y=ys, context=prompt_embs, seq_len=seq_len,
                    state=state_features, embodiment_id=embodiment_id,
                    action=noisy_actions, timestep_action=timestep_action, 
                    clean_x=latents.transpose(1, 2),
                    **_attn_flag,
                )
            else:
                video_noise_pred, action_noise_pred = self.model(
                    noisy_latents.transpose(1, 2), timestep=timestep, timestep_action=timestep_action, 
                    clip_feature=clip_feas, y=ys, context=prompt_embs, seq_len=seq_len,
                    state=state_features, embodiment_id=embodiment_id,
                    clean_x=latents.transpose(1, 2),
                    **_attn_flag,
                )


            num_valid_chunks = data["num_valid_chunks"]  # shape [B] or None
            if (num_valid_chunks != -1).any(): # means pad_to_max_frames_zero3 equals true, we are using zero3 padding
                B = noise.shape[0]
                # noise shape after transpose: [B, T_latent, C, H, W]
                T_latent = noise.shape[1]              # e.g. 9
                num_real_blocks = (T_latent - 1) // self.num_frame_per_block  # e.g. (9-1)//2 = 4
                assert num_real_blocks == 4 # This recipe requires four real action blocks.

                # Build mask over all T_latent positions: ref frame always 1,
                # each block contributes num_frame_per_block consecutive positions.
                # latent_mask: [B, T_latent]
                latent_mask = torch.zeros(B, T_latent, device=self._device)
                latent_mask[:, 0] = 1.0  # reference frame always valid
                # action_chunk_mask: [B, num_real_blocks * num_action_per_block]
                action_chunk_mask = torch.zeros(B, num_real_blocks * self.model.num_action_per_block, device=self._device)
                total_nv = 0
                for b in range(B):
                    nv = int(num_valid_chunks[b].item())
                    total_nv += nv
                    assert nv <= num_real_blocks
                    # valid latent positions: 1 .. 1 + nv*num_frame_per_block
                    latent_mask[b, 1 : 1 + nv * self.num_frame_per_block] = 1.0
                    action_chunk_mask[b, : nv * self.model.num_action_per_block] = 1.0
                video_full_mask = latent_mask  # [B, T_latent]
                cprint(f"total_num_valid_chunks == {total_nv}, ratio: {total_nv / (B*num_real_blocks)}", color="yellow")
            else:
                video_full_mask = None
                action_chunk_mask = None

            # Per-sample dynamics loss
            dynamics_loss_per_sample = torch.nn.functional.mse_loss(
                video_noise_pred.float(), training_target.float(), reduction='none'
            ).mean(dim=(1,3,4))  # shape: [B, num_latent_frames]

            if video_full_mask is not None:
                dynamics_loss_per_sample = dynamics_loss_per_sample * video_full_mask
            weight_dynamics = dynamics_loss_per_sample * self.scheduler.training_weight(timestep.flatten(0, 1)).unflatten(0, (noise.shape[0], noise.shape[1])).to(self._device)
            if video_full_mask is not None:
                weighted_dynamics_loss = weight_dynamics.sum() / (video_full_mask.sum() + 1e-8)
            else:
                weighted_dynamics_loss = weight_dynamics.mean()
            
            if actions.numel() > 0:
                action_loss_per_sample = torch.nn.functional.mse_loss(
                    action_noise_pred.float(), training_target_action.float(), reduction='none'
                ) * action_mask  # shape: [B, T_action, D]

                cprint("has_real_action.shape", has_real_action.shape, color="green")
                cprint("action_loss_per_sample.shape", action_loss_per_sample.shape, color="green")
                cprint("training_target_action.shape", training_target_action.shape, color="green")
                cprint("dynamics_loss_per_sample.shape", dynamics_loss_per_sample.shape, color="green")

                action_loss_per_sample = has_real_action[:, None, None].float() * action_loss_per_sample # apply has_real_action
                if action_chunk_mask is not None:
                    action_loss_per_sample = action_loss_per_sample * action_chunk_mask[:, :, None]
                weight_action = action_loss_per_sample.mean(dim=2) * self.scheduler.training_weight(
                    timestep_action.flatten(0, 1),
                ).unflatten(0, (noise_action.shape[0], noise_action.shape[1])).to(self._device)
                if action_chunk_mask is not None:
                    weighted_action_loss = weight_action.sum() / (action_chunk_mask.sum() + 1e-8)
                else:
                    weighted_action_loss = weight_action.mean()
                loss = weighted_dynamics_loss + weighted_action_loss
            else:
                weighted_action_loss = torch.tensor(0.0, device=self._device)
                loss = weighted_dynamics_loss
            # loss = dynamics_loss_per_sample.mean()

        # Record log
        output_dict = {
            "loss": loss,
            "dynamics_loss": weighted_dynamics_loss,
            "action_loss": weighted_action_loss,
        }

        return BatchFeature(data=output_dict)

    def generate_noise(self, shape, seed=None, device="cpu", dtype=torch.float16):
        generator = None if seed is None else torch.Generator(device).manual_seed(seed)
        noise = torch.randn(shape, generator=generator, device=device, dtype=dtype)
        return noise
    
    def _get_caches(
        self, kv_caches_input: list[KVCacheType], skip_cfg: bool = False,
    ) -> list[KVCacheType]:
        if self.ip_size > 1:
            assert self.cfg_scale != 1.0, "cfg_scale must be != 1.0 when ip_size > 1"
            assert len(kv_caches_input) == 2
            if self.ip_rank == 0:
                kv_caches = [kv_caches_input[0]]
            else:
                kv_caches = [kv_caches_input[1]]
        else:
            assert len(kv_caches_input) <= 2
            kv_caches = [kv_caches_input[0]]
            if self.cfg_scale != 1.0 and not skip_cfg:
                kv_caches.append(kv_caches_input[1])
        return kv_caches

    def _prepare_text_inputs(self, data: BatchFeature, skip_cfg: bool = False) -> list[tuple[torch.Tensor, torch.Tensor]]:

        if self.ip_size > 1:
            assert self.cfg_scale != 1.0, "cfg_scale must be != 1.0 when ip_size > 1"
            if self.ip_rank == 0:
                text_inputs = [(data["text"], data["text_attention_mask"])]
            else:
                text_inputs = [(data["text_negative"], data["text_attention_mask_negative"])]
        else:
            text_inputs = [(data["text"], data["text_attention_mask"])]
            if self.cfg_scale != 1.0 and not skip_cfg:
                text_inputs.append((data["text_negative"], data["text_attention_mask_negative"]))
        return text_inputs


    def _run_diffusion_steps(
        self,
        noisy_input: torch.Tensor,
        timestep: torch.Tensor,
        action: torch.Tensor,
        timestep_action: torch.Tensor,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
        context: torch.Tensor,
        seq_len: int,
        y: torch.Tensor,
        clip_feature: torch.Tensor,
        kv_caches: list[KVCacheType],
        crossattn_caches: list[KVCacheType],
        kv_cache_metadata: dict[str, bool | int],
        action_attend_to_noisy_video: bool | None = None,
        action_only: bool = False,
        skip_cfg: bool = False,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        predictions = []
        for index, prompt_emb in enumerate(context):
            kv_cache = kv_caches[index]
            crossattn_cache = crossattn_caches[index]

            # when only inference action, skip cfg for uncond
            is_uncond = (self.ip_size > 1 and self.ip_rank != 0) or (self.ip_size == 1 and index > 0)
            if skip_cfg and is_uncond:
                obs_noise_pred = torch.zeros_like(noisy_input)
                action_noise_pred = torch.zeros(
                    action.shape[0], action.shape[1], self.model.action_dim,
                    device=action.device, dtype=action.dtype,
                )
                predictions.append((obs_noise_pred, action_noise_pred))
                continue

            if not kv_cache_metadata["update_kv_cache"] and self.trt_engine is not None and not action_only:
                assert False, "why trt_engine is working?"
                obs_noise_pred, action_noise_pred = self.trt_engine(
                    noisy_input,
                    timestep,
                    action=action,
                    timestep_action=timestep_action,
                    state=state,
                    context=prompt_emb,
                    y=y,
                    clip_feature=clip_feature,
                    kv_cache=kv_cache,
                )
            else:
                _extra_kwargs = {}
                if action_attend_to_noisy_video is not None:
                    _extra_kwargs["action_attend_to_noisy_video"] = action_attend_to_noisy_video
                if action_only:
                    _extra_kwargs["action_only"] = True
                obs_noise_pred, action_noise_pred, updated_kv_caches = self.model(
                    noisy_input,
                    timestep,
                    action=action,
                    timestep_action=timestep_action,
                    state=state,
                    embodiment_id=embodiment_id,
                    context=prompt_emb,
                    seq_len=seq_len,
                    y=y,
                    clip_feature=clip_feature,
                    kv_cache=kv_cache,
                    crossattn_cache=crossattn_cache,
                    current_start_frame=kv_cache_metadata["start_frame"],
                    **_extra_kwargs,
                )
                if kv_cache_metadata["update_kv_cache"]:
                    for block_index, updated_kv_cache in enumerate(updated_kv_caches):
                        if isinstance(updated_kv_cache, tuple):
                            # fp8 path: (data, scale) tuple — clone each leaf.
                            kv_cache[block_index] = tuple(t.clone() for t in updated_kv_cache)
                        else:
                            kv_cache[block_index] = updated_kv_cache.clone()
            obs_noise_pred = obs_noise_pred.clone()
            if action_noise_pred is not None:
                action_noise_pred = action_noise_pred.clone()
            else:
                action_noise_pred = torch.tensor(0.0, device=obs_noise_pred.device)
            predictions.append((obs_noise_pred, action_noise_pred))
        return self._exchange_predictions(predictions)

    def _exchange_predictions(
        self,
        predictions: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if self.ip_size == 1:
            return predictions

        assert len(predictions) == 1
        my_predictions = list(predictions[0])

        other_predictions = [torch.empty_like(pred) for pred in my_predictions]

        send_ops = [
            dist.P2POp(op=dist.isend, tensor=pred, group_peer=(self.ip_rank + 1) % self.ip_size, group=self.ip_group)
            for pred in my_predictions
        ]
        recv_ops = [
            dist.P2POp(op=dist.irecv, tensor=other_pred, group_peer=(self.ip_rank + 1) % self.ip_size, group=self.ip_group)
            for other_pred in other_predictions
        ]
        ops = send_ops + recv_ops

        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()

        output_predictions: list[tuple[torch.Tensor, torch.Tensor] | None] = [None for _ in range(self.ip_size)]
        output_predictions[self.ip_rank] = tuple(my_predictions)
        output_predictions[(self.ip_rank + 1) % self.ip_size] = tuple(other_predictions)
        assert all(isinstance(pred, tuple) for pred in output_predictions)
        return cast(list[tuple[torch.Tensor, torch.Tensor]], output_predictions)
    
    def should_run_model(self, index, current_timestep, prev_predictions, action_only=False):

        if not self.dynamic_cache_schedule or action_only:
            return self.dit_step_mask[index]

        # Always run first 2 steps to establish history
        if len(prev_predictions) < 2:
            return True

        if self.skip_countdown > 1:
            self.skip_countdown -= 1
            return False
        elif self.skip_countdown == 1:
            self.skip_countdown = 0 
            return True

        v_last = prev_predictions[-1][1].flatten(1).float()
        v_prev = prev_predictions[-2][1].flatten(1).float()
        sim = torch.nn.functional.cosine_similarity(v_last, v_prev, dim=1).mean()

        thresholds = [0.95, 0.93]
        countdowns = [4, 2]

        for threshold, countdown in zip(thresholds, countdowns):
            if sim > threshold:
                self.skip_countdown = countdown
                return False

        return True

    # inference function
    def lazy_joint_video_action(self, backbone_output: BatchFeature, action_input: BatchFeature, latent_video: torch.Tensor | None = None, action_only_inference: bool | None = None, action_attend_to_noisy_video: bool | None = None) -> BatchFeature:
        # Resolve runtime flags: parameter takes priority, then stored instance defaults.
        _action_only_inference = self.action_only_inference if action_only_inference is None else action_only_inference
        # action_attend_to_noisy_video=None means the model-level default will be used when
        # passed down to _run_diffusion_steps → self.model.
        _action_attend_to_noisy_video = self.action_attend_to_noisy_video if action_attend_to_noisy_video is None else action_attend_to_noisy_video

        if _action_only_inference:
            assert not _action_attend_to_noisy_video, (
                "action_only_inference requires action_attend_to_noisy_video=False"
            )

        start_time = time.perf_counter()

        # Tracking time taken on GPU for various operations.
        start_text_encoder_event = torch.cuda.Event(enable_timing=True)
        end_text_encoder_event = torch.cuda.Event(enable_timing=True)
        start_image_encoder_event = torch.cuda.Event(enable_timing=True)
        end_image_encoder_event = torch.cuda.Event(enable_timing=True)
        start_vae_event = torch.cuda.Event(enable_timing=True)
        end_vae_event = torch.cuda.Event(enable_timing=True)
        start_kv_event = torch.cuda.Event(enable_timing=True)
        end_kv_event = torch.cuda.Event(enable_timing=True)
        start_diffusion_events = [torch.cuda.Event(enable_timing=True) for _ in range(self.num_inference_steps)]
        end_diffusion_events = [torch.cuda.Event(enable_timing=True) for _ in range(self.num_inference_steps)]

        self.set_frozen_modules_to_eval_mode()
        data = action_input 
        
        videos = data["images"]

        embodiment_id = action_input.embodiment_id
        state_features = action_input.state

        videos = rearrange(videos, "b t h w c -> b c t h w")

        if videos.dtype == torch.uint8:
            videos = videos.float() / 255.0
            videos = videos.to(dtype=self.dtype)
            b, c, t, h, w = videos.shape
            videos = videos.permute(0, 2, 1, 3, 4)  # [b, t, c, h, w]
            videos = videos.reshape(b * t, c, h, w)
            videos = self.normalize_video(videos)
            videos = videos.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)  # back to [b, c, t, h, w]
            assert videos.min() >= -1.0 and videos.max() <= 1.0, "videos must be in [-1,1] range"
            videos = videos.to(dtype=self.dtype)

        state_features = state_features.to(dtype=torch.bfloat16)
        videos = videos.to(dtype=torch.bfloat16)

        if self.language is None:
            print("language is None, reset current_start_frame to 0")
            self.language = data["text"]
            self.current_start_frame = 0
        elif not torch.equal(self.language, data["text"]):
            print("language changed, reset current_start_frame to 0")
            self.current_start_frame = 0
            self.language = data["text"]
        elif videos.shape[2] == 1:
            print("videos.shape[2] == 1, reset current_start_frame to 0")
            self.current_start_frame = 0
        elif self.current_start_frame >= self.model.local_attn_size:
            print("current_start_frame >= local_attn_size, reset current_start_frame to 0")
            self.current_start_frame = 0

        print("self.model.local_attn_size: ", self.model.local_attn_size)
        
        if self.ip_rank == 0:
            print("videos shape", videos.shape, self.num_frames)

        start_text_encoder_event.record()

        text_inputs = self._prepare_text_inputs(data, skip_cfg=_action_only_inference)
        prompt_embs = [self.encode_prompt(text, attention_mask) for text, attention_mask in text_inputs]

        end_text_encoder_event.record()
        
        start_image_encoder_event.record()

        _, _, num_frames, height, width = videos.shape  # shape (B, C=3, 1 or 4 or 9, 176, 320)
        if videos.shape[2] == 4 or videos.shape[2] == 9:
            # special case for real-world eval where language is updated # wow!
            image = videos[:, :, -1:].transpose(1, 2)
        else:
            image = videos[:, :, :1].transpose(1, 2)

        if self.current_start_frame == 0:
            print("encode the latest frame as condition image")
            clip_feas, ys, image = self.encode_image(image, self.num_frames, height, width)
            self.clip_feas = clip_feas.to(dtype=image.dtype)
            self.ys = ys.to(dtype=image.dtype)
        
        assert self.clip_feas is not None and self.ys is not None, "clip_feas and ys must be set"

        end_image_encoder_event.record()

        start_vae_event.record()

        if latent_video is not None and self.current_start_frame != 0:
            image = latent_video
            if self.ip_rank == 0:
                print("image shape@@", image.shape)
        elif self.current_start_frame != 0:
            # this is for real world execution
            if (videos.shape[2] - 1) // 4 == self.num_frame_per_block:
                print("no further action")
            elif videos.shape[2] // 4 != self.num_frame_per_block:
                # Repeating videos along dim 2.
                repeat_factor = self.num_frame_per_block // (videos.shape[2] // 4)
                videos = torch.repeat_interleave(videos, repeat_factor, dim=2)
            
                first_frame = videos[:, :, 0:1]  # Extract first frame
                videos = torch.cat([first_frame, videos], dim=2)
            else: 
                first_frame = videos[:, :, 0:1]  # Extract first frame
                videos = torch.cat([first_frame, videos], dim=2)
           
            image = self.vae.encode(
                videos,
                tiled=self.tiled,
                tile_size=(self.tile_size_height, self.tile_size_width),
                tile_stride=(self.tile_stride_height, self.tile_stride_width),
            )

        end_vae_event.record()

        noise_obs = self.generate_noise((image.shape[0], 16, self.num_frame_per_block, height//8, width//8), seed=self.seed, device='cuda', dtype=torch.bfloat16)
        noise_action = self.generate_noise((image.shape[0], self.action_horizon, self.model.action_dim), seed=self.seed, device='cuda', dtype=torch.bfloat16)
        batch_size, num_channels, num_latent_frames, height, width = noise_obs.shape
        ######### Generate video #########
        frame_seqlen = int(height * width / 4)
        seq_len = frame_seqlen * num_latent_frames

        image = image.transpose(1, 2)
        noise_obs = noise_obs.transpose(1, 2)

        if self.current_start_frame == 0:
            # Reinitialize KV cache and crossattn cache for each new sequence.
            self.kv_cache1, self.kv_cache_neg = self._create_kv_caches(
                batch_size=batch_size,
                dtype=noise_obs.dtype,
                device=noise_obs.device,
                frame_seqlen=frame_seqlen,
            )
            self.crossattn_cache, self.crossattn_cache_neg = self._create_crossattn_caches(
                batch_size=batch_size,
                dtype=noise_obs.dtype,
                device=noise_obs.device,
            )

        assert self.kv_cache1 is not None
        assert self.kv_cache_neg is not None
        assert self.crossattn_cache is not None
        assert self.crossattn_cache_neg is not None
        kv_caches = self._get_caches(
            [self.kv_cache1, self.kv_cache_neg],
            skip_cfg=_action_only_inference,
        )
        crossattn_caches = self._get_caches(
            [self.crossattn_cache, self.crossattn_cache_neg],
            skip_cfg=_action_only_inference,
        )

        start_kv_event.record()

        if self.current_start_frame == 0:
            timestep = torch.ones([batch_size, 1], device=noise_obs.device, dtype=torch.int64) * 0
            self._run_diffusion_steps(
                noisy_input=image.transpose(1, 2),
                timestep=timestep * 0,
                action=None,
                timestep_action=None,
                state=None,
                embodiment_id=None,
                context=prompt_embs,
                seq_len=frame_seqlen,
                y=self.ys[:, :, 0:1],
                clip_feature=self.clip_feas,
                kv_caches=kv_caches,
                crossattn_caches=crossattn_caches,
                kv_cache_metadata=dict(
                    start_frame=0,
                    update_kv_cache=True,
                ),
            )
            self.current_start_frame += 1
            
        timestep = torch.ones([batch_size, self.num_frame_per_block], device=noise_obs.device, dtype=torch.int64) * 0

        if self.current_start_frame != 1:
            current_ref_latents = image[:, -self.num_frame_per_block:]
            if self.current_start_frame <= self.ys.shape[2]:
                y = self.ys[:, :, self.current_start_frame - self.num_frame_per_block : self.current_start_frame]
            else:
                y = self.ys[:, :, -self.num_frame_per_block:]
            self._run_diffusion_steps(
                noisy_input=current_ref_latents.transpose(1, 2),
                timestep=timestep * 0,
                action=None,
                timestep_action=None,
                state=None,
                embodiment_id=None,
                context=prompt_embs,
                seq_len=seq_len,
                y=y,
                clip_feature=self.clip_feas,
                kv_caches=kv_caches,
                crossattn_caches=crossattn_caches,
                kv_cache_metadata=dict(
                    start_frame=self.current_start_frame - self.num_frame_per_block,
                    update_kv_cache=True,
                ),
            )

        end_kv_event.record()

        noisy_input = noise_obs
        noisy_input_action = noise_action

        # Step 3.1: Spatial denoising loop

        sample_scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.scheduler.num_train_timesteps,
            shift=1,
            use_dynamic_shifting=False)
        sample_scheduler_action = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.scheduler.num_train_timesteps,
            shift=1,
            use_dynamic_shifting=False)
        sample_scheduler.set_timesteps(
            self.num_inference_steps, device=noise_obs.device, shift=self.sigma_shift)
        sample_scheduler_action.set_timesteps(
            self.num_inference_steps, device=noise_obs.device, shift=self.sigma_shift)

        # Decoupled inference: video sigmas end at video_final_noise instead of 0
        # This rescales the schedule so video still takes all denoising steps, 
        # but ends at a higher noise level (e.g., 1.0 → 0.9 → 0.8 instead of 1.0 → 0.5 → 0.0)
        if self.config.decouple_inference_noise:
            video_final_noise = self.config.video_inference_final_noise
            # Rescale video sigmas: map [sigma_max, 0] -> [sigma_max, video_final_noise]
            sigma_max = sample_scheduler.sigmas[0].item()
            sample_scheduler.sigmas = sample_scheduler.sigmas * (sigma_max - video_final_noise) / sigma_max + video_final_noise
            sample_scheduler.timesteps = (sample_scheduler.sigmas[:-1] * 1000).to(torch.int64)
            if self.ip_rank == 0:
                print(f"Decoupled inference: video sigmas {sigma_max:.3f} -> {sample_scheduler.sigmas[-1].item():.3f}")

        start_diffusion_events = [torch.cuda.Event(enable_timing=True) for _ in sample_scheduler.timesteps]
        end_diffusion_events = [torch.cuda.Event(enable_timing=True) for _ in sample_scheduler.timesteps]
        prev_predictions = [] 
        self.skip_countdown = 0
        dit_compute_steps = 0
        for index, current_timestep in enumerate(sample_scheduler.timesteps):
            start_diffusion_events[index].record()

            # Get timesteps from respective schedulers
            action_timestep = sample_scheduler_action.timesteps[index]
            video_timestep = sample_scheduler.timesteps[index]  # Already rescaled if decoupled

            # set current timestep
            timestep = torch.ones(
                [batch_size, self.num_frame_per_block],
                device=noise_obs.device,
                dtype=torch.int64,
            ) * video_timestep
            timestep_action = torch.ones(
                [batch_size, self.action_horizon],
                device=noise_obs.device,
                dtype=torch.int64,
            ) * action_timestep

            should_run_model = self.should_run_model(index, current_timestep, prev_predictions, action_only=_action_only_inference)
            if should_run_model:
                dit_compute_steps += 1
                if self.current_start_frame + self.num_frame_per_block <= self.ys.shape[2]:
                    y = self.ys[:, :, self.current_start_frame : self.current_start_frame + self.num_frame_per_block]
                else:
                    y = self.ys[:, :, -self.num_frame_per_block:]
                predictions = self._run_diffusion_steps(
                    noisy_input=noisy_input.transpose(1, 2),
                    timestep=timestep,
                    action=noisy_input_action,
                    timestep_action=timestep_action,
                    state=state_features,
                    embodiment_id=embodiment_id,
                    context=prompt_embs,
                    seq_len=seq_len,
                    y=y,
                    clip_feature=self.clip_feas,
                    kv_caches=kv_caches,
                    crossattn_caches=crossattn_caches,
                    kv_cache_metadata=dict(
                        start_frame=self.current_start_frame,
                        update_kv_cache=False,
                    ),
                    action_attend_to_noisy_video=_action_attend_to_noisy_video,
                    action_only=_action_only_inference,
                    skip_cfg=_action_only_inference,
                )
                flow_pred_cond, flow_pred_cond_action = predictions[0]

                if _action_only_inference:
                    flow_pred = None
                else:
                    flow_pred_uncond, flow_pred_uncond_action = predictions[1]
                    flow_pred = flow_pred_uncond + self.cfg_scale * (flow_pred_cond - flow_pred_uncond)
                prev_predictions.append((current_timestep, flow_pred, flow_pred_cond_action))
                max_cache_size = 2
                if len(prev_predictions) > max_cache_size:
                    prev_predictions.pop(0)

            else:
                assert len(prev_predictions) > 0, "prev_predictions must be set when skipping"
                _, flow_pred, flow_pred_cond_action = prev_predictions[-1]

            end_diffusion_events[index].record()

            if not _action_only_inference:
                # Video: denoising step (uses rescaled schedule if decoupled)
                noisy_input = sample_scheduler.step(
                    model_output=flow_pred.transpose(1, 2),
                    timestep=video_timestep,
                    sample=noisy_input,
                    step_index=index,
                    return_dict=False,
                )[0]

            # Action: always fully denoises with standard schedule (1000->0)
            noisy_input_action = sample_scheduler_action.step(
                model_output=flow_pred_cond_action,
                timestep=action_timestep,
                sample=noisy_input_action,
                step_index=index,
                return_dict=False,
            )[0]

        latents_action = noisy_input_action

        if _action_only_inference:
            # Video generation was skipped; advance the frame counter and return
            # only the action prediction. The noisy_input tensor was never updated
            # so it still holds the initial random noise — callers should not use it.
            self.current_start_frame += self.num_frame_per_block
            output = None
        else:
            latents = noisy_input
            output = latents
            if self.current_start_frame == 1:
                output = torch.cat([image, output], dim=1)
            self.current_start_frame += self.num_frame_per_block

        # Do torch.cuda.synchronize() to ensure all operations are completed before timing.
        # This isn't expected to affect inference performance since it's at the end of an inference step.
        torch.cuda.synchronize()

        total_time = time.perf_counter() - start_time
        text_encoder_time = start_text_encoder_event.elapsed_time(end_text_encoder_event) / 1000
        image_encoder_time = start_image_encoder_event.elapsed_time(end_image_encoder_event) / 1000
        vae_time = start_vae_event.elapsed_time(end_vae_event) / 1000
        kv_creation_time = start_kv_event.elapsed_time(end_kv_event) / 1000
        diffusion_times = [s.elapsed_time(e) for s, e in zip(start_diffusion_events, end_diffusion_events)]
        diffusion_time = sum(diffusion_times) / 1000
        scheduler_time = total_time - kv_creation_time - diffusion_time - text_encoder_time - image_encoder_time - vae_time

        if self.ip_rank == 0:
            print(f"Time taken: Total {total_time:.2f} seconds, "
                  f"Text Encoder {text_encoder_time:.2f} seconds, "
                  f"Image Encoder {image_encoder_time:.2f} seconds, "
                  f"VAE {vae_time:.2f} seconds, "
                  f"KV Cache Creation {kv_creation_time:.2f} seconds, "
                  f"Diffusion {diffusion_time:.2f} seconds, "
                  f"DIT Compute Steps {dit_compute_steps} steps, "
                  f"Scheduler {scheduler_time:.2f} seconds")

        video_pred = None if output is None else output.transpose(1, 2)
        return BatchFeature(data={"action_pred": latents_action, "video_pred": video_pred})

    # ------------------------------------------------------------------ #
    #                    Real-Time Chunking (RTC) support                 #
    # ------------------------------------------------------------------ #
    def _create_soft_mask(self, H, d, s, schedule="exponential", device="cpu"):
        """Soft guidance-weight mask for RTC inpainting (Eq. 5 of the RTC paper,
        "Real-Time Execution of Action Chunking Flow Policies").

            W_i = 1                              if i < d              (frozen prefix)
                = c_i * (e^{c_i} - 1)/(e - 1)     if d <= i < H - s     (soft overlap)
                = 0                              if i >= H - s         (free / new)
            with c_i = (H - s - i) / (H - s - d + 1)

        d = inference_delay, s = execution_horizon, H = action_horizon.
        Returns a (H,) tensor of weights in [0, 1].
        """
        mask = torch.zeros(H, device=device)
        overlap_end = H - s
        if schedule == "hard":
            mask[:d] = 1.0
        elif schedule == "linear":
            mask[:d] = 1.0
            if d < overlap_end:
                idx = torch.arange(d, overlap_end, device=device).float()
                mask[d:overlap_end] = 1.0 - (idx - d) / (overlap_end - d)
        elif schedule == "exponential":
            mask[:d] = 1.0
            if d < overlap_end:
                idx = torch.arange(d, overlap_end, device=device).float()
                c_i = (overlap_end - idx) / (overlap_end - d + 1)
                e = torch.tensor(torch.e, device=device)
                mask[d:overlap_end] = c_i * (torch.exp(c_i) - 1) / (e - 1)
        else:
            raise ValueError(f"Unknown RTC mask schedule: {schedule}")
        return mask

    def _rtc_build_target(self, s: int) -> torch.Tensor | None:
        """Shift the stored previous *normalized* chunk left by ``s`` (execution_horizon)
        so it lines up in world-time with the chunk we are about to generate:
        new_chunk[0:H-s] should track prev_chunk[s:H]. The trailing ``s`` entries are
        free (mask == 0) so their target value does not matter.
        """
        prev = self._rtc_prev_action_norm
        if prev is None:
            return None
        H = prev.shape[1]
        target = torch.zeros_like(prev)
        if s < H:
            target[:, : H - s, :] = prev[:, s:, :]
        return target

    def lazy_joint_video_action_rtc(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        rtc_commit: bool = True,
        inference_delay: int = 10,
        execution_horizon: int = 12,
        mask_schedule: str = "exponential",
        guidance_weight: float = 5.0,
    ) -> BatchFeature:
        """Action-only Real-Time Chunking inference.

        Differences from ``lazy_joint_video_action``:
          * action_only is mandatory (video denoising is fully skipped);
          * the action denoising loop applies RTC pseudo-inverse guidance (ΠGDM,
            J≈I approximation -- no backprop through the DiT because it is
            torch.compile'd + fp8 quantized under torch.inference_mode);
          * KV cache follows "Option C": the block machinery is byte-identical to the
            normal path on ``rtc_commit`` steps (stride-2, in-distribution), while
            ``rtc_commit=False`` steps reuse the cache and re-plan at the last committed
            block position without advancing ``current_start_frame``.
        """
        if self.rtc_stride1:
            return self._lazy_joint_video_action_rtc_stride1(
                backbone_output, action_input,
                inference_delay=inference_delay,
                execution_horizon=execution_horizon,
                mask_schedule=mask_schedule,
                guidance_weight=guidance_weight,
            )
        self.set_frozen_modules_to_eval_mode()
        data = action_input
        videos = data["images"]
        embodiment_id = action_input.embodiment_id
        state_features = action_input.state

        videos = rearrange(videos, "b t h w c -> b c t h w")
        if videos.dtype == torch.uint8:
            videos = videos.float() / 255.0
            videos = videos.to(dtype=self.dtype)
            b, c, t, h, w = videos.shape
            videos = videos.permute(0, 2, 1, 3, 4)
            videos = videos.reshape(b * t, c, h, w)
            videos = self.normalize_video(videos)
            videos = videos.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
            videos = videos.to(dtype=self.dtype)
        state_features = state_features.to(dtype=torch.bfloat16)
        videos = videos.to(dtype=torch.bfloat16)

        # ---- sequence-reset bookkeeping (same triggers as the normal path) ----
        # new_session: genuinely a new episode -> drop RTC continuity.
        # kv_wrap: KV window is full -> re-init cache but KEEP the previous chunk so RTC
        #          guidance stays continuous across the (model-internal) window reset.
        new_session = False
        kv_wrap = False
        if self.language is None:
            self.language = data["text"]
            self.current_start_frame = 0
            new_session = True
        elif not torch.equal(self.language, data["text"]):
            self.current_start_frame = 0
            self.language = data["text"]
            new_session = True
        elif videos.shape[2] == 1:
            self.current_start_frame = 0
            new_session = True
        elif rtc_commit and self.current_start_frame >= self.model.local_attn_size:
            # Only a COMMIT step needs a fresh block position. Non-commit steps just
            # re-plan at the last committed (still in-window) block, so they must NOT
            # wrap -- otherwise cf=9 on a non-commit step would prematurely reset the
            # cache and desync the even/odd commit cadence around the window boundary.
            self.current_start_frame = 0
            kv_wrap = True
        if new_session:
            self._rtc_prev_action_norm = None
        if new_session or kv_wrap:
            rtc_commit = True  # must commit / re-init the cache on any reset.

        text_inputs = self._prepare_text_inputs(data, skip_cfg=True)
        prompt_embs = [self.encode_prompt(text, attention_mask) for text, attention_mask in text_inputs]

        _, _, num_frames, height, width = videos.shape
        if videos.shape[2] == 4 or videos.shape[2] == 9:
            image = videos[:, :, -1:].transpose(1, 2)
        else:
            image = videos[:, :, :1].transpose(1, 2)

        if self.current_start_frame == 0:
            clip_feas, ys, image = self.encode_image(image, self.num_frames, height, width)
            self.clip_feas = clip_feas.to(dtype=image.dtype)
            self.ys = ys.to(dtype=image.dtype)
        assert self.clip_feas is not None and self.ys is not None, "clip_feas and ys must be set"

        # VAE-encode the observed frames into latents (only needed for a commit re-cache).
        if rtc_commit and self.current_start_frame != 0:
            if (videos.shape[2] - 1) // 4 == self.num_frame_per_block:
                pass
            elif videos.shape[2] // 4 != self.num_frame_per_block:
                repeat_factor = self.num_frame_per_block // (videos.shape[2] // 4)
                videos = torch.repeat_interleave(videos, repeat_factor, dim=2)
                first_frame = videos[:, :, 0:1]
                videos = torch.cat([first_frame, videos], dim=2)
            else:
                first_frame = videos[:, :, 0:1]
                videos = torch.cat([first_frame, videos], dim=2)
            image = self.vae.encode(
                videos,
                tiled=self.tiled,
                tile_size=(self.tile_size_height, self.tile_size_width),
                tile_stride=(self.tile_stride_height, self.tile_stride_width),
            )

        noise_obs = self.generate_noise(
            (image.shape[0], 16, self.num_frame_per_block, height // 8, width // 8),
            seed=self.seed, device='cuda', dtype=torch.bfloat16,
        )
        noise_action = self.generate_noise(
            (image.shape[0], self.action_horizon, self.model.action_dim),
            seed=self.seed, device='cuda', dtype=torch.bfloat16,
        )
        batch_size, num_channels, num_latent_frames, _h8, _w8 = noise_obs.shape
        frame_seqlen = int(_h8 * _w8 / 4)
        seq_len = frame_seqlen * num_latent_frames

        image = image.transpose(1, 2)
        noise_obs = noise_obs.transpose(1, 2)

        # ---- KV / crossattn caches ----
        if self.current_start_frame == 0:
            self.kv_cache1, self.kv_cache_neg = self._create_kv_caches(
                batch_size=batch_size, dtype=noise_obs.dtype, device=noise_obs.device, frame_seqlen=frame_seqlen)
            self.crossattn_cache, self.crossattn_cache_neg = self._create_crossattn_caches(
                batch_size=batch_size, dtype=noise_obs.dtype, device=noise_obs.device)
        assert self.kv_cache1 is not None and self.crossattn_cache is not None
        kv_caches = self._get_caches([self.kv_cache1, self.kv_cache_neg], skip_cfg=True)
        crossattn_caches = self._get_caches([self.crossattn_cache, self.crossattn_cache_neg], skip_cfg=True)

        if rtc_commit:
            # (a) initial condition frame -> fills KV cache position 0.
            if self.current_start_frame == 0:
                timestep = torch.ones([batch_size, 1], device=noise_obs.device, dtype=torch.int64) * 0
                self._run_diffusion_steps(
                    noisy_input=image.transpose(1, 2), timestep=timestep * 0,
                    action=None, timestep_action=None, state=None, embodiment_id=None,
                    context=prompt_embs, seq_len=frame_seqlen, y=self.ys[:, :, 0:1],
                    clip_feature=self.clip_feas, kv_caches=kv_caches, crossattn_caches=crossattn_caches,
                    kv_cache_metadata=dict(start_frame=0, update_kv_cache=True),
                )
                self.current_start_frame += 1
            # (b) re-cache the previous block's *observed* clean latents.
            if self.current_start_frame != 1:
                current_ref_latents = image[:, -self.num_frame_per_block:]
                if self.current_start_frame <= self.ys.shape[2]:
                    y = self.ys[:, :, self.current_start_frame - self.num_frame_per_block: self.current_start_frame]
                else:
                    y = self.ys[:, :, -self.num_frame_per_block:]
                self._run_diffusion_steps(
                    noisy_input=current_ref_latents.transpose(1, 2),
                    timestep=torch.ones([batch_size, self.num_frame_per_block], device=noise_obs.device, dtype=torch.int64) * 0,
                    action=None, timestep_action=None, state=None, embodiment_id=None,
                    context=prompt_embs, seq_len=seq_len, y=y, clip_feature=self.clip_feas,
                    kv_caches=kv_caches, crossattn_caches=crossattn_caches,
                    kv_cache_metadata=dict(start_frame=self.current_start_frame - self.num_frame_per_block, update_kv_cache=True),
                )
            block_start = self.current_start_frame
        else:
            # Non-commit: reuse the cache untouched, re-plan at the last committed block.
            block_start = self._rtc_last_block_start

        # ---- action denoising loop (action-only) with RTC guidance ----
        noisy_input = noise_obs
        noisy_input_action = noise_action

        sample_scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.scheduler.num_train_timesteps, shift=1, use_dynamic_shifting=False)
        sample_scheduler_action = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.scheduler.num_train_timesteps, shift=1, use_dynamic_shifting=False)
        sample_scheduler.set_timesteps(self.num_inference_steps, device=noise_obs.device, shift=self.sigma_shift)
        sample_scheduler_action.set_timesteps(self.num_inference_steps, device=noise_obs.device, shift=self.sigma_shift)

        # RTC guidance target + mask (skipped on the first step of a sequence).
        H = self.action_horizon
        d, s = int(inference_delay), int(execution_horizon)
        assert 0 < d and d <= s and s <= H - d, f"RTC constraint violated: need 0<d<=s<=H-d, got d={d}, s={s}, H={H}"
        rtc_target = self._rtc_build_target(s)
        rtc_guide = rtc_target is not None
        if rtc_guide:
            rtc_mask = self._create_soft_mask(H, d, s, schedule=mask_schedule, device=noise_obs.device).view(1, -1, 1)
            rtc_target = rtc_target.to(device=noise_obs.device, dtype=noise_action.dtype)

        if block_start + self.num_frame_per_block <= self.ys.shape[2]:
            y = self.ys[:, :, block_start: block_start + self.num_frame_per_block]
        else:
            y = self.ys[:, :, -self.num_frame_per_block:]

        prev_predictions = []
        self.skip_countdown = 0
        for index, current_timestep in enumerate(sample_scheduler.timesteps):
            action_timestep = sample_scheduler_action.timesteps[index]
            video_timestep = sample_scheduler.timesteps[index]
            timestep = torch.ones([batch_size, self.num_frame_per_block], device=noise_obs.device, dtype=torch.int64) * video_timestep
            timestep_action = torch.ones([batch_size, self.action_horizon], device=noise_obs.device, dtype=torch.int64) * action_timestep

            if self.should_run_model(index, current_timestep, prev_predictions, action_only=True):
                predictions = self._run_diffusion_steps(
                    noisy_input=noisy_input.transpose(1, 2), timestep=timestep,
                    action=noisy_input_action, timestep_action=timestep_action,
                    state=state_features, embodiment_id=embodiment_id, context=prompt_embs,
                    seq_len=seq_len, y=y, clip_feature=self.clip_feas,
                    kv_caches=kv_caches, crossattn_caches=crossattn_caches,
                    kv_cache_metadata=dict(start_frame=block_start, update_kv_cache=False),
                    action_attend_to_noisy_video=False, action_only=True, skip_cfg=True,
                )
                _, flow_pred_cond_action = predictions[0]
                prev_predictions.append((current_timestep, None, flow_pred_cond_action))
                if len(prev_predictions) > 2:
                    prev_predictions.pop(0)
            else:
                _, _, flow_pred_cond_action = prev_predictions[-1]

            # ---- RTC pseudo-inverse guidance (ΠGDM, J≈I) ----
            if rtc_guide:
                # keep sigma / guidance math in fp32 for stability; cast velocity back after.
                sigma_t = sample_scheduler_action.sigmas[index].float()
                _v = flow_pred_cond_action.float()
                pred_x0 = noisy_input_action.float() - sigma_t * _v
                error = (rtc_target.float() - pred_x0) * rtc_mask.float()
                inv_r2 = (sigma_t ** 2 + (1 - sigma_t) ** 2) / (sigma_t ** 2)
                c = torch.nan_to_num(sigma_t / (1 - sigma_t), posinf=float(guidance_weight))
                g = torch.clamp(c * inv_r2, max=float(guidance_weight))
                flow_pred_cond_action = (_v - g * error).to(flow_pred_cond_action.dtype)

            noisy_input_action = sample_scheduler_action.step(
                model_output=flow_pred_cond_action, timestep=action_timestep,
                sample=noisy_input_action, step_index=index, return_dict=False)[0]

        latents_action = noisy_input_action

        # Remember this chunk (normalized) for next step's guidance, and advance cf only on commit.
        self._rtc_prev_action_norm = latents_action.detach().clone()
        if rtc_commit:
            self._rtc_last_block_start = block_start
            self.current_start_frame += self.num_frame_per_block

        return BatchFeature(data={"action_pred": latents_action, "video_pred": None})

    def _lazy_joint_video_action_rtc_stride1(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        inference_delay: int = 10,
        execution_horizon: int = 12,
        mask_schedule: str = "exponential",
        guidance_weight: float = 5.0,
    ) -> BatchFeature:
        """Action-only RTC with a **stride-1** KV cache (alternative to Option C).

        Key differences from ``lazy_joint_video_action_rtc`` (Option C):
          * EVERY step commits: we VAE-encode ONLY this step's execution window (the last 2
            frames the server sent, duplicated to 4) into exactly ONE latent, and append it
            to the KV cache, advancing ``current_start_frame`` by 1 (not 2).
          * The action *generation* side is byte-identical to Option C: we still generate a
            ``num_frame_per_block`` (=2) latent block of 24 actions at RoPE phase
            ``block_start = current_start_frame``. Only what gets *written* into KV changes.

        Why this is (mostly) in-distribution:
          * KV is an append+roll window; ``current_start_frame`` only sets the RoPE phase, and
            phases stay consecutive integers 0,1,2,... just like Option C / training.
          * The action-only denoise reads the cached clean latents with flat attention (no
            block mask), so it does not care whether the clean latents were written 1- or
            2-at-a-time.
          * The only genuinely new bits are (a) encoding one execution window into 1 latent
            and (b) writing clean latents one frame at a time.

        Cache/phase invariant (verified by hand):
          entering a non-init step with ``cf``, KV holds ``cf-1`` clean latents (phases
          ``0..cf-2``); we write the observed latent at phase ``cf-1`` (KV -> ``cf``), then
          generate the 2-latent block at phases ``cf, cf+1`` (just beyond the observed KV),
          and finally advance ``cf += 1``.
        """
        self.set_frozen_modules_to_eval_mode()
        data = action_input
        videos = data["images"]
        embodiment_id = action_input.embodiment_id
        state_features = action_input.state

        videos = rearrange(videos, "b t h w c -> b c t h w")
        if videos.dtype == torch.uint8:
            videos = videos.float() / 255.0
            videos = videos.to(dtype=self.dtype)
            b, c, t, h, w = videos.shape
            videos = videos.permute(0, 2, 1, 3, 4)
            videos = videos.reshape(b * t, c, h, w)
            videos = self.normalize_video(videos)
            videos = videos.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
            videos = videos.to(dtype=self.dtype)
        state_features = state_features.to(dtype=torch.bfloat16)
        videos = videos.to(dtype=torch.bfloat16)

        # ---- sequence-reset bookkeeping ----
        # new_session: new episode -> drop RTC continuity and start the KV window fresh.
        # kv_wrap: the KV window would overflow (or generation would leave the trained
        #          [0, local_attn_size-1] phase range) -> re-init the cache but KEEP the
        #          previous chunk so RTC guidance stays continuous across the reset.
        new_session = False
        kv_wrap = False
        language_changed = False
        if self.language is None:
            self.language = data["text"]
            self.current_start_frame = 0
            new_session = True
            language_changed = True
        elif not torch.equal(self.language, data["text"]):
            self.current_start_frame = 0
            self.language = data["text"]
            new_session = True
            language_changed = True
        elif videos.shape[2] == 1:
            self.current_start_frame = 0
            new_session = True
        elif self.current_start_frame >= self.model.local_attn_size - (self.num_frame_per_block - 1):
            # Wrap before block_start would push generation past phase local_attn_size-1.
            # With local_attn_size=9, nfpb=2 -> wrap at cf>=8 (max block_start=7 => phases 7,8),
            # matching Option C's maximum trained phase.
            self.current_start_frame = 0
            kv_wrap = True
        if new_session:
            self._rtc_prev_action_norm = None

        # Text embedding is a pure function of the (fixed) prompt tokens, and the model
        # caches the cross-attn K/V after the first forward of each KV window (see
        # crossattn_cache "is_init" in wan2_1_submodule). Re-encoding every step just
        # re-runs the umT5-xxl text encoder for an identical result. Cache it and only
        # re-encode when the prompt actually changes (or on the very first call).
        # `language_changed` is derived from the broadcast data["text"], so all ranks
        # take this branch in lockstep -- no collective desync.
        if language_changed or self._cached_prompt_embs is None:
            text_inputs = self._prepare_text_inputs(data, skip_cfg=True)
            self._cached_prompt_embs = [
                self.encode_prompt(text, attention_mask)
                for text, attention_mask in text_inputs
            ]
        prompt_embs = self._cached_prompt_embs

        _, _, num_frames, height, width = videos.shape
        if videos.shape[2] == 4 or videos.shape[2] == 9:
            image = videos[:, :, -1:].transpose(1, 2)
        else:
            image = videos[:, :, :1].transpose(1, 2)

        if self.current_start_frame == 0:
            clip_feas, ys, image = self.encode_image(image, self.num_frames, height, width)
            self.clip_feas = clip_feas.to(dtype=image.dtype)
            self.ys = ys.to(dtype=image.dtype)
        assert self.clip_feas is not None and self.ys is not None, "clip_feas and ys must be set"

        # boqianli: Commit one content latent per RTC execution window so the
        # observed-history cache advances by one phase with each robot update.
        # Only needed on non-init steps (init uses the encode_image anchor latent above).
        #
        # Mirror the production convention (lazy_joint_video_action): a KV latent must be a
        # "content" latent aggregating 4 real frames (= 12 actions), NOT the causal VAE's
        # first "boundary" latent (which encodes a single frame and is always discarded).
        # So we (1) duplicate this step's 2 real frames -> 4 to match the training rate of
        # 4 frames/latent, (2) prepend one boundary frame -> 5 frames so the VAE emits 2
        # latents, and (3) keep only the LAST one (dropping the boundary latent), exactly
        # like the production path takes image[:, -num_frame_per_block:].
        if self.current_start_frame != 0:
            obs_frames = videos[:, :, -2:]
            obs_frames = torch.repeat_interleave(obs_frames, 2, dim=2)  # 2 -> 4 (4 frames/latent)
            first_frame = obs_frames[:, :, 0:1]
            obs_frames = torch.cat([first_frame, obs_frames], dim=2)    # 4 -> 5 (prepend boundary)
            image = self.vae.encode(
                obs_frames,
                tiled=self.tiled,
                tile_size=(self.tile_size_height, self.tile_size_width),
                tile_stride=(self.tile_stride_height, self.tile_stride_width),
            )
            # 5 frames -> 1 + (5-1)//4 = 2 latents; keep the content latent, drop the boundary.
            image = image[:, :, -1:]

        noise_obs = self.generate_noise(
            (image.shape[0], 16, self.num_frame_per_block, height // 8, width // 8),
            seed=self.seed, device='cuda', dtype=torch.bfloat16,
        )
        noise_action = self.generate_noise(
            (image.shape[0], self.action_horizon, self.model.action_dim),
            seed=self.seed, device='cuda', dtype=torch.bfloat16,
        )
        batch_size, num_channels, num_latent_frames, _h8, _w8 = noise_obs.shape
        frame_seqlen = int(_h8 * _w8 / 4)
        seq_len = frame_seqlen * num_latent_frames  # generation block = num_frame_per_block latents

        image = image.transpose(1, 2)      # (B, num_latents, 16, h8, w8)
        noise_obs = noise_obs.transpose(1, 2)

        # ---- KV / crossattn caches ----
        if self.current_start_frame == 0:
            self.kv_cache1, self.kv_cache_neg = self._create_kv_caches(
                batch_size=batch_size, dtype=noise_obs.dtype, device=noise_obs.device, frame_seqlen=frame_seqlen)
            self.crossattn_cache, self.crossattn_cache_neg = self._create_crossattn_caches(
                batch_size=batch_size, dtype=noise_obs.dtype, device=noise_obs.device)
        assert self.kv_cache1 is not None and self.crossattn_cache is not None
        kv_caches = self._get_caches([self.kv_cache1, self.kv_cache_neg], skip_cfg=True)
        crossattn_caches = self._get_caches([self.crossattn_cache, self.crossattn_cache_neg], skip_cfg=True)

        if self.current_start_frame == 0:
            # (init) condition/anchor latent -> fills KV cache phase 0.
            timestep = torch.ones([batch_size, 1], device=noise_obs.device, dtype=torch.int64) * 0
            self._run_diffusion_steps(
                noisy_input=image.transpose(1, 2), timestep=timestep * 0,
                action=None, timestep_action=None, state=None, embodiment_id=None,
                context=prompt_embs, seq_len=frame_seqlen, y=self.ys[:, :, 0:1],
                clip_feature=self.clip_feas, kv_caches=kv_caches, crossattn_caches=crossattn_caches,
                kv_cache_metadata=dict(start_frame=0, update_kv_cache=True),
            )
            self.current_start_frame += 1  # cf: 0 -> 1
            block_start = self.current_start_frame  # generate at phase 1 (KV has phase 0 only)
        else:
            # (commit) append the single observed latent for the window just executed.
            write_phase = self.current_start_frame - 1  # KV currently holds phases 0..cf-2
            obs_latent = image[:, -1:]                  # (B, 1, 16, h8, w8)
            if write_phase + 1 <= self.ys.shape[2]:
                y_write = self.ys[:, :, write_phase: write_phase + 1]
            else:
                y_write = self.ys[:, :, -1:]
            self._run_diffusion_steps(
                noisy_input=obs_latent.transpose(1, 2),
                timestep=torch.ones([batch_size, 1], device=noise_obs.device, dtype=torch.int64) * 0,
                action=None, timestep_action=None, state=None, embodiment_id=None,
                context=prompt_embs, seq_len=frame_seqlen, y=y_write, clip_feature=self.clip_feas,
                kv_caches=kv_caches, crossattn_caches=crossattn_caches,
                kv_cache_metadata=dict(start_frame=write_phase, update_kv_cache=True),
            )
            block_start = self.current_start_frame  # KV now holds phases 0..cf-1; gen at cf

        # ---- action denoising loop (action-only) with RTC guidance ----
        noisy_input = noise_obs
        noisy_input_action = noise_action

        sample_scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.scheduler.num_train_timesteps, shift=1, use_dynamic_shifting=False)
        sample_scheduler_action = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.scheduler.num_train_timesteps, shift=1, use_dynamic_shifting=False)
        sample_scheduler.set_timesteps(self.num_inference_steps, device=noise_obs.device, shift=self.sigma_shift)
        sample_scheduler_action.set_timesteps(self.num_inference_steps, device=noise_obs.device, shift=self.sigma_shift)

        H = self.action_horizon
        d, s = int(inference_delay), int(execution_horizon)
        assert 0 < d and d <= s and s <= H - d, f"RTC constraint violated: need 0<d<=s<=H-d, got d={d}, s={s}, H={H}"
        rtc_target = self._rtc_build_target(s)
        rtc_guide = rtc_target is not None
        if rtc_guide:
            rtc_mask = self._create_soft_mask(H, d, s, schedule=mask_schedule, device=noise_obs.device).view(1, -1, 1)
            rtc_target = rtc_target.to(device=noise_obs.device, dtype=noise_action.dtype)

        if block_start + self.num_frame_per_block <= self.ys.shape[2]:
            y = self.ys[:, :, block_start: block_start + self.num_frame_per_block]
        else:
            y = self.ys[:, :, -self.num_frame_per_block:]

        prev_predictions = []
        self.skip_countdown = 0
        for index, current_timestep in enumerate(sample_scheduler.timesteps):
            action_timestep = sample_scheduler_action.timesteps[index]
            video_timestep = sample_scheduler.timesteps[index]
            timestep = torch.ones([batch_size, self.num_frame_per_block], device=noise_obs.device, dtype=torch.int64) * video_timestep
            timestep_action = torch.ones([batch_size, self.action_horizon], device=noise_obs.device, dtype=torch.int64) * action_timestep

            if self.should_run_model(index, current_timestep, prev_predictions, action_only=True):
                predictions = self._run_diffusion_steps(
                    noisy_input=noisy_input.transpose(1, 2), timestep=timestep,
                    action=noisy_input_action, timestep_action=timestep_action,
                    state=state_features, embodiment_id=embodiment_id, context=prompt_embs,
                    seq_len=seq_len, y=y, clip_feature=self.clip_feas,
                    kv_caches=kv_caches, crossattn_caches=crossattn_caches,
                    kv_cache_metadata=dict(start_frame=block_start, update_kv_cache=False),
                    action_attend_to_noisy_video=False, action_only=True, skip_cfg=True,
                )
                _, flow_pred_cond_action = predictions[0]
                prev_predictions.append((current_timestep, None, flow_pred_cond_action))
                if len(prev_predictions) > 2:
                    prev_predictions.pop(0)
            else:
                _, _, flow_pred_cond_action = prev_predictions[-1]

            # ---- RTC pseudo-inverse guidance (ΠGDM, J≈I) ----
            if rtc_guide:
                sigma_t = sample_scheduler_action.sigmas[index].float()
                _v = flow_pred_cond_action.float()
                pred_x0 = noisy_input_action.float() - sigma_t * _v
                error = (rtc_target.float() - pred_x0) * rtc_mask.float()
                inv_r2 = (sigma_t ** 2 + (1 - sigma_t) ** 2) / (sigma_t ** 2)
                c = torch.nan_to_num(sigma_t / (1 - sigma_t), posinf=float(guidance_weight))
                g = torch.clamp(c * inv_r2, max=float(guidance_weight))
                flow_pred_cond_action = (_v - g * error).to(flow_pred_cond_action.dtype)

            noisy_input_action = sample_scheduler_action.step(
                model_output=flow_pred_cond_action, timestep=action_timestep,
                sample=noisy_input_action, step_index=index, return_dict=False)[0]

        latents_action = noisy_input_action

        # Remember this chunk for next step's guidance; advance cf by 1 (stride-1).
        self._rtc_prev_action_norm = latents_action.detach().clone()
        self._rtc_last_block_start = block_start
        self.current_start_frame += 1

        return BatchFeature(data={"action_pred": latents_action, "video_pred": None})

    # inference function with constant history
    def lazy_joint_video_action_with_constant_history(self, backbone_output: BatchFeature, action_input: BatchFeature, latent_video: torch.Tensor | None = None, action_only_inference: bool | None = None, action_attend_to_noisy_video: bool | None = None) -> BatchFeature:
        # Resolve runtime flags: parameter takes priority, then stored instance defaults.
        _action_only_inference = self.action_only_inference if action_only_inference is None else action_only_inference
        # action_attend_to_noisy_video=None means the model-level default will be used when
        # passed down to _run_diffusion_steps → self.model.
        _action_attend_to_noisy_video = self.action_attend_to_noisy_video if action_attend_to_noisy_video is None else action_attend_to_noisy_video

        if _action_only_inference:
            assert not _action_attend_to_noisy_video, (
                "action_only_inference requires action_attend_to_noisy_video=False"
            )

        start_time = time.perf_counter()

        # Tracking time taken on GPU for various operations.
        start_text_encoder_event = torch.cuda.Event(enable_timing=True)
        end_text_encoder_event = torch.cuda.Event(enable_timing=True)
        start_image_encoder_event = torch.cuda.Event(enable_timing=True)
        end_image_encoder_event = torch.cuda.Event(enable_timing=True)
        start_vae_event = torch.cuda.Event(enable_timing=True)
        end_vae_event = torch.cuda.Event(enable_timing=True)
        start_kv_event = torch.cuda.Event(enable_timing=True)
        end_kv_event = torch.cuda.Event(enable_timing=True)
        start_diffusion_events = [torch.cuda.Event(enable_timing=True) for _ in range(self.num_inference_steps)]
        end_diffusion_events = [torch.cuda.Event(enable_timing=True) for _ in range(self.num_inference_steps)]

        self.set_frozen_modules_to_eval_mode()
        data = action_input 
        
        videos = data["images"]

        embodiment_id = action_input.embodiment_id
        state_features = action_input.state

        videos = rearrange(videos, "b t h w c -> b c t h w")

        if videos.dtype == torch.uint8:
            videos = videos.float() / 255.0
            videos = videos.to(dtype=self.dtype)
            b, c, t, h, w = videos.shape
            videos = videos.permute(0, 2, 1, 3, 4)  # [b, t, c, h, w]
            videos = videos.reshape(b * t, c, h, w)
            videos = self.normalize_video(videos)
            videos = videos.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)  # back to [b, c, t, h, w]
            assert videos.min() >= -1.0 and videos.max() <= 1.0, "videos must be in [-1,1] range"
            videos = videos.to(dtype=self.dtype)

        state_features = state_features.to(dtype=torch.bfloat16)
        videos = videos.to(dtype=torch.bfloat16)

        _needs_replay = False
        if self.language is None:
            print("language is None, reset current_start_frame to 0")
            self.language = data["text"]
            self.current_start_frame = 0
            self._history_buffer = []
        elif not torch.equal(self.language, data["text"]):
            print("language changed, reset current_start_frame to 0")
            self.current_start_frame = 0
            self.language = data["text"]
            self._history_buffer = []
        elif videos.shape[2] == 1:
            print("videos.shape[2] == 1, reset current_start_frame to 0")
            self.current_start_frame = 0
            self._history_buffer = []
        elif self.current_start_frame >= self.model.local_attn_size:
            _needs_replay = True
            print(f"current_start_frame ({self.current_start_frame}) >= local_attn_size ({self.model.local_attn_size}), will replay KV cache")

        print("self.model.local_attn_size: ", self.model.local_attn_size)
        
        if self.ip_rank == 0:
            print("videos shape", videos.shape, self.num_frames)

        start_text_encoder_event.record()

        text_inputs = self._prepare_text_inputs(data, skip_cfg=_action_only_inference)
        prompt_embs = [self.encode_prompt(text, attention_mask) for text, attention_mask in text_inputs]

        end_text_encoder_event.record()
        
        start_image_encoder_event.record()

        _, _, num_frames, height, width = videos.shape  # shape (B, C=3, 1 or 4 or 9, 176, 320)
        _pixel_height, _pixel_width = height, width
        if videos.shape[2] == 4 or videos.shape[2] == 9:
            # special case for real-world eval where language is updated # wow!
            image = videos[:, :, -1:].transpose(1, 2)
        else:
            image = videos[:, :, :1].transpose(1, 2)

        _raw_last_frame = image.clone()

        if self.current_start_frame == 0:
            print("encode the latest frame as condition image")
            clip_feas, ys, image = self.encode_image(image, self.num_frames, height, width)
            self.clip_feas = clip_feas.to(dtype=image.dtype)
            self.ys = ys.to(dtype=image.dtype)
        
        assert self.clip_feas is not None and self.ys is not None, "clip_feas and ys must be set"

        end_image_encoder_event.record()

        start_vae_event.record()

        if latent_video is not None and self.current_start_frame != 0:
            image = latent_video
            if self.ip_rank == 0:
                print("image shape@@", image.shape)
        elif self.current_start_frame != 0:
            # this is for real world execution
            if (videos.shape[2] - 1) // 4 == self.num_frame_per_block:
                print("no further action")
            elif videos.shape[2] // 4 != self.num_frame_per_block:
                # Repeating videos along dim 2.
                repeat_factor = self.num_frame_per_block // (videos.shape[2] // 4)
                videos = torch.repeat_interleave(videos, repeat_factor, dim=2)
            
                first_frame = videos[:, :, 0:1]  # Extract first frame
                videos = torch.cat([first_frame, videos], dim=2)
            else: 
                first_frame = videos[:, :, 0:1]  # Extract first frame
                videos = torch.cat([first_frame, videos], dim=2)
           
            image = self.vae.encode(
                videos,
                tiled=self.tiled,
                tile_size=(self.tile_size_height, self.tile_size_width),
                tile_stride=(self.tile_stride_height, self.tile_stride_width),
            )

        end_vae_event.record()

        noise_obs = self.generate_noise((image.shape[0], 16, self.num_frame_per_block, height//8, width//8), seed=self.seed, device='cuda', dtype=torch.bfloat16)
        noise_action = self.generate_noise((image.shape[0], self.action_horizon, self.model.action_dim), seed=self.seed, device='cuda', dtype=torch.bfloat16)
        batch_size, num_channels, num_latent_frames, height, width = noise_obs.shape
        ######### Generate video #########
        frame_seqlen = int(height * width / 4)
        seq_len = frame_seqlen * num_latent_frames

        image = image.transpose(1, 2)
        noise_obs = noise_obs.transpose(1, 2)
        _current_vae_latent = image.clone() if self.current_start_frame != 0 else None

        if self.current_start_frame == 0 or _needs_replay:
            # Reinitialize KV cache and crossattn cache for each new sequence.
            self.kv_cache1, self.kv_cache_neg = self._create_kv_caches(
                batch_size=batch_size,
                dtype=noise_obs.dtype,
                device=noise_obs.device,
                frame_seqlen=frame_seqlen,
            )
            self.crossattn_cache, self.crossattn_cache_neg = self._create_crossattn_caches(
                batch_size=batch_size,
                dtype=noise_obs.dtype,
                device=noise_obs.device,
            )

        assert self.kv_cache1 is not None
        assert self.kv_cache_neg is not None
        assert self.crossattn_cache is not None
        assert self.crossattn_cache_neg is not None
        kv_caches = self._get_caches(
            [self.kv_cache1, self.kv_cache_neg],
            skip_cfg=_action_only_inference,
        )
        crossattn_caches = self._get_caches(
            [self.crossattn_cache, self.crossattn_cache_neg],
            skip_cfg=_action_only_inference,
        )

        start_kv_event.record()

        if _needs_replay:
            buf = self._history_buffer
            print(f"Replay: rebuilding KV cache from {len(buf)} buffered entries")

            clip_feas, ys, cond_latent = self.encode_image(
                buf[0][0], self.num_frames, _pixel_height, _pixel_width)
            self.clip_feas = clip_feas.to(dtype=cond_latent.dtype)
            self.ys = ys.to(dtype=cond_latent.dtype)

            self.current_start_frame = 0
            _ts_cond = torch.ones([batch_size, 1], device=noise_obs.device, dtype=torch.int64) * 0
            self._run_diffusion_steps(
                noisy_input=cond_latent,
                timestep=_ts_cond * 0,
                action=None,
                timestep_action=None,
                state=None,
                embodiment_id=None,
                context=prompt_embs,
                seq_len=frame_seqlen,
                y=self.ys[:, :, 0:1],
                clip_feature=self.clip_feas,
                kv_caches=kv_caches,
                crossattn_caches=crossattn_caches,
                kv_cache_metadata=dict(
                    start_frame=0,
                    update_kv_cache=True,
                ),
            )
            self.current_start_frame = 1

            _ts_obs = torch.ones(
                [batch_size, self.num_frame_per_block],
                device=noise_obs.device, dtype=torch.int64) * 0
            for _buf_idx in range(1, len(buf)):
                self.current_start_frame += self.num_frame_per_block
                _sf = self.current_start_frame - self.num_frame_per_block
                _replay_lat = buf[_buf_idx][1][:, -self.num_frame_per_block:]
                if self.current_start_frame <= self.ys.shape[2]:
                    _y = self.ys[:, :, _sf:self.current_start_frame]
                else:
                    _y = self.ys[:, :, -self.num_frame_per_block:]
                self._run_diffusion_steps(
                    noisy_input=_replay_lat.transpose(1, 2),
                    timestep=_ts_obs * 0,
                    action=None,
                    timestep_action=None,
                    state=None,
                    embodiment_id=None,
                    context=prompt_embs,
                    seq_len=seq_len,
                    y=_y,
                    clip_feature=self.clip_feas,
                    kv_caches=kv_caches,
                    crossattn_caches=crossattn_caches,
                    kv_cache_metadata=dict(
                        start_frame=_sf,
                        update_kv_cache=True,
                    ),
                )

            self.current_start_frame += self.num_frame_per_block
            print(f"Replay: done, csf={self.current_start_frame}")

        elif self.current_start_frame == 0:
            timestep = torch.ones([batch_size, 1], device=noise_obs.device, dtype=torch.int64) * 0
            self._run_diffusion_steps(
                noisy_input=image.transpose(1, 2),
                timestep=timestep * 0,
                action=None,
                timestep_action=None,
                state=None,
                embodiment_id=None,
                context=prompt_embs,
                seq_len=frame_seqlen,
                y=self.ys[:, :, 0:1],
                clip_feature=self.clip_feas,
                kv_caches=kv_caches,
                crossattn_caches=crossattn_caches,
                kv_cache_metadata=dict(
                    start_frame=0,
                    update_kv_cache=True,
                ),
            )
            self.current_start_frame += 1
            
        timestep = torch.ones([batch_size, self.num_frame_per_block], device=noise_obs.device, dtype=torch.int64) * 0

        if self.current_start_frame != 1:
            current_ref_latents = image[:, -self.num_frame_per_block:]
            if self.current_start_frame <= self.ys.shape[2]:
                y = self.ys[:, :, self.current_start_frame - self.num_frame_per_block : self.current_start_frame]
            else:
                y = self.ys[:, :, -self.num_frame_per_block:]
            self._run_diffusion_steps(
                noisy_input=current_ref_latents.transpose(1, 2),
                timestep=timestep * 0,
                action=None,
                timestep_action=None,
                state=None,
                embodiment_id=None,
                context=prompt_embs,
                seq_len=seq_len,
                y=y,
                clip_feature=self.clip_feas,
                kv_caches=kv_caches,
                crossattn_caches=crossattn_caches,
                kv_cache_metadata=dict(
                    start_frame=self.current_start_frame - self.num_frame_per_block,
                    update_kv_cache=True,
                ),
            )

        end_kv_event.record()

        noisy_input = noise_obs
        noisy_input_action = noise_action

        # Step 3.1: Spatial denoising loop

        sample_scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.scheduler.num_train_timesteps,
            shift=1,
            use_dynamic_shifting=False)
        sample_scheduler_action = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.scheduler.num_train_timesteps,
            shift=1,
            use_dynamic_shifting=False)
        sample_scheduler.set_timesteps(
            self.num_inference_steps, device=noise_obs.device, shift=self.sigma_shift)
        sample_scheduler_action.set_timesteps(
            self.num_inference_steps, device=noise_obs.device, shift=self.sigma_shift)

        # Decoupled inference: video sigmas end at video_final_noise instead of 0
        # This rescales the schedule so video still takes all denoising steps, 
        # but ends at a higher noise level (e.g., 1.0 → 0.9 → 0.8 instead of 1.0 → 0.5 → 0.0)
        if self.config.decouple_inference_noise:
            video_final_noise = self.config.video_inference_final_noise
            # Rescale video sigmas: map [sigma_max, 0] -> [sigma_max, video_final_noise]
            sigma_max = sample_scheduler.sigmas[0].item()
            sample_scheduler.sigmas = sample_scheduler.sigmas * (sigma_max - video_final_noise) / sigma_max + video_final_noise
            sample_scheduler.timesteps = (sample_scheduler.sigmas[:-1] * 1000).to(torch.int64)
            if self.ip_rank == 0:
                print(f"Decoupled inference: video sigmas {sigma_max:.3f} -> {sample_scheduler.sigmas[-1].item():.3f}")

        start_diffusion_events = [torch.cuda.Event(enable_timing=True) for _ in sample_scheduler.timesteps]
        end_diffusion_events = [torch.cuda.Event(enable_timing=True) for _ in sample_scheduler.timesteps]
        prev_predictions = [] 
        self.skip_countdown = 0
        dit_compute_steps = 0
        for index, current_timestep in enumerate(sample_scheduler.timesteps):
            start_diffusion_events[index].record()

            # Get timesteps from respective schedulers
            action_timestep = sample_scheduler_action.timesteps[index]
            video_timestep = sample_scheduler.timesteps[index]  # Already rescaled if decoupled

            # set current timestep
            timestep = torch.ones(
                [batch_size, self.num_frame_per_block],
                device=noise_obs.device,
                dtype=torch.int64,
            ) * video_timestep
            timestep_action = torch.ones(
                [batch_size, self.action_horizon],
                device=noise_obs.device,
                dtype=torch.int64,
            ) * action_timestep

            should_run_model = self.should_run_model(index, current_timestep, prev_predictions, action_only=_action_only_inference)
            if should_run_model:
                dit_compute_steps += 1
                if self.current_start_frame + self.num_frame_per_block <= self.ys.shape[2]:
                    y = self.ys[:, :, self.current_start_frame : self.current_start_frame + self.num_frame_per_block]
                else:
                    y = self.ys[:, :, -self.num_frame_per_block:]
                predictions = self._run_diffusion_steps(
                    noisy_input=noisy_input.transpose(1, 2),
                    timestep=timestep,
                    action=noisy_input_action,
                    timestep_action=timestep_action,
                    state=state_features,
                    embodiment_id=embodiment_id,
                    context=prompt_embs,
                    seq_len=seq_len,
                    y=y,
                    clip_feature=self.clip_feas,
                    kv_caches=kv_caches,
                    crossattn_caches=crossattn_caches,
                    kv_cache_metadata=dict(
                        start_frame=self.current_start_frame,
                        update_kv_cache=False,
                    ),
                    action_attend_to_noisy_video=_action_attend_to_noisy_video,
                    action_only=_action_only_inference,
                    skip_cfg=_action_only_inference,
                )
                flow_pred_cond, flow_pred_cond_action = predictions[0]

                if _action_only_inference:
                    flow_pred = None
                else:
                    flow_pred_uncond, flow_pred_uncond_action = predictions[1]
                    flow_pred = flow_pred_uncond + self.cfg_scale * (flow_pred_cond - flow_pred_uncond)
                prev_predictions.append((current_timestep, flow_pred, flow_pred_cond_action))
                max_cache_size = 2
                if len(prev_predictions) > max_cache_size:
                    prev_predictions.pop(0)

            else:
                assert len(prev_predictions) > 0, "prev_predictions must be set when skipping"
                _, flow_pred, flow_pred_cond_action = prev_predictions[-1]

            end_diffusion_events[index].record()

            if not _action_only_inference:
                # Video: denoising step (uses rescaled schedule if decoupled)
                noisy_input = sample_scheduler.step(
                    model_output=flow_pred.transpose(1, 2),
                    timestep=video_timestep,
                    sample=noisy_input,
                    step_index=index,
                    return_dict=False,
                )[0]

            # Action: always fully denoises with standard schedule (1000->0)
            noisy_input_action = sample_scheduler_action.step(
                model_output=flow_pred_cond_action,
                timestep=action_timestep,
                sample=noisy_input_action,
                step_index=index,
                return_dict=False,
            )[0]

        latents_action = noisy_input_action

        if _action_only_inference:
            # Video generation was skipped; advance the frame counter and return
            # only the action prediction. The noisy_input tensor was never updated
            # so it still holds the initial random noise — callers should not use it.
            self.current_start_frame += self.num_frame_per_block
            output = None
        else:
            latents = noisy_input
            output = latents
            if self.current_start_frame == 1:
                output = torch.cat([image, output], dim=1)
            self.current_start_frame += self.num_frame_per_block

        # Do torch.cuda.synchronize() to ensure all operations are completed before timing.
        # This isn't expected to affect inference performance since it's at the end of an inference step.
        torch.cuda.synchronize()

        total_time = time.perf_counter() - start_time
        text_encoder_time = start_text_encoder_event.elapsed_time(end_text_encoder_event) / 1000
        image_encoder_time = start_image_encoder_event.elapsed_time(end_image_encoder_event) / 1000
        vae_time = start_vae_event.elapsed_time(end_vae_event) / 1000
        kv_creation_time = start_kv_event.elapsed_time(end_kv_event) / 1000
        diffusion_times = [s.elapsed_time(e) for s, e in zip(start_diffusion_events, end_diffusion_events)]
        diffusion_time = sum(diffusion_times) / 1000
        scheduler_time = total_time - kv_creation_time - diffusion_time - text_encoder_time - image_encoder_time - vae_time

        if self.ip_rank == 0:
            print(f"Time taken: Total {total_time:.2f} seconds, "
                  f"Text Encoder {text_encoder_time:.2f} seconds, "
                  f"Image Encoder {image_encoder_time:.2f} seconds, "
                  f"VAE {vae_time:.2f} seconds, "
                  f"KV Cache Creation {kv_creation_time:.2f} seconds, "
                  f"Diffusion {diffusion_time:.2f} seconds, "
                  f"DIT Compute Steps {dit_compute_steps} steps, "
                  f"Scheduler {scheduler_time:.2f} seconds")

        if _current_vae_latent is not None:
            self._history_buffer.append((_raw_last_frame, _current_vae_latent))
            _max_buf = (self.model.local_attn_size - self.num_frame_per_block - 1) // self.num_frame_per_block
            if len(self._history_buffer) > _max_buf:
                self._history_buffer = self._history_buffer[-_max_buf:]

        video_pred = None if output is None else output.transpose(1, 2)
        return BatchFeature(data={"action_pred": latents_action, "video_pred": video_pred})


    def cache_predict_order1(self, current_timestep, timestep_1, f1, timestep_2, f2):
        h_curr = current_timestep - timestep_1
        h_past = timestep_1 - timestep_2

        v_prime = (f1 - f2) / h_past

        # Prediction 
        damping_factor = 0.25
        flow_pred = f1 + (v_prime * h_curr) * damping_factor
        return flow_pred

    def post_initialize(self):
        # Move models to the cuda device and set the dtype to bfloat16.
        print("Moving models to the cuda device and setting the dtype to bfloat16.")
        self.model.to(device=self._device, dtype=torch.bfloat16)
        self.text_encoder.to(device=self._device, dtype=torch.bfloat16)
        self.image_encoder.to(device=self._device, dtype=torch.bfloat16)
        self.vae.to(device=self._device, dtype=torch.bfloat16)
        import os
        ENABLE_TENSORRT = os.getenv("ENABLE_TENSORRT", "False").lower() == "true"
        LOAD_TRT_ENGINE = os.getenv("LOAD_TRT_ENGINE", None)
        REGIONAL_COMPILE = os.getenv("REGIONAL_COMPILE", "False").lower() == "true"

        # Torch compile the modules.
        if not ENABLE_TENSORRT:
            print("Torch compiling the Wan, TextEncoder, ImageEncoder, and VAE modules.")

            if REGIONAL_COMPILE:
                # Compile each transformer block instead of the whole stack. The
                # blocks share one code object, so a new shape re-traces a single
                # block rather than all of them. The block loops clone each block's
                # outputs out of cudagraph-owned memory (see _clone_kv_out).
                print(f"[compile] REGIONAL_COMPILE=1: compiling {len(self.model.blocks)} "
                      "DiT blocks individually (shared artifact) instead of the full stack")
                self.model._regional_cudagraph_blocks = True
                for _block in self.model.blocks:
                    _block.forward = torch.compile(
                        mode="reduce-overhead", fullgraph=True, dynamic=False,
                    )(_block.forward)
            else:
                self.model._forward_blocks = torch.compile(
                    mode="reduce-overhead", fullgraph=True, dynamic=False,
                )(self.model._forward_blocks)

                self.model._forward_action_only_blocks = torch.compile(
                    mode="reduce-overhead", fullgraph=True, dynamic=False,
                )(self.model._forward_action_only_blocks)

            self.text_encoder.forward = torch.compile(
                mode="reduce-overhead", fullgraph=True, dynamic=False,
            )(self.text_encoder.forward)

            self.image_encoder.model.visual.forward = torch.compile(
                mode="reduce-overhead", fullgraph=True, dynamic=False,
            )(self.image_encoder.model.visual.forward)

            self.vae.model.encode = torch.compile(
                mode="reduce-overhead", fullgraph=True, dynamic=False,
            )(self.vae.model.encode)
        
        self.trt_engine = None
        if LOAD_TRT_ENGINE is not None:
            print(f"Loading TRT engine from {LOAD_TRT_ENGINE}")
            import groot.control.main.vla.tensorrt_utils as trt_utils
            model_path = LOAD_TRT_ENGINE
            self.trt_engine = trt_utils.load_tensorrt_engine(model_path, model_type="ar_14B")

    @torch.inference_mode()
    def warmup_compile(self, height: int = 176, width: int = 320, warmup_modes: str = "both"):
        """Run dummy inference calls to trigger all torch.compile recompilations
        upfront so that real inference never hits compilation latency.

        Args:
            height: Input image height.
            width: Input image width.
            warmup_modes: Which inference modes to warm up. One of:
                - ``"both"`` (default): warm up normal and action_only modes.
                - ``"normal"``: warm up only normal (video+action) mode.
                - ``"action_only"``: warm up only action-only mode.

        A full cycle of current_start_frame values is: 0 → 1 → 3 → 5 → ... → (>=local_attn_size → sliding window).
        We need to exercise:
          1. Initial frame (videos.shape[2]==1, current_start_frame resets to 0)
          2. Subsequent chunks (videos.shape[2]==4, current_start_frame!=0, !=1)
          3. Sliding window path (current_start_frame >= local_attn_size)
        This ensures every distinct KV-cache length (including post-trim shapes
        during sliding) has been compiled.
        """
        import time as _time

        GREEN = "\033[92m"
        YELLOW = "\033[93m"
        RESET = "\033[0m"

        all_modes = {
            "normal": ("normal", False, True),
            "action_only": ("action_only", True, False),
        }




        if warmup_modes == "both":
            modes = [all_modes["normal"], all_modes["action_only"]]
        elif warmup_modes in all_modes:
            modes = [all_modes[warmup_modes]]
        else:
            raise ValueError(
                f"warmup_modes must be 'both', 'normal', or 'action_only', got '{warmup_modes}'"
            )

        local_attn_size = self.model.local_attn_size
        num_fpb = self.num_frame_per_block

        num_chunks_to_fill = max(
            (local_attn_size - 1 + num_fpb - 1) // num_fpb, 1
        )
        # 1 initial + chunks to fill KV cache + 1 sliding window call
        calls_per_mode = 1 + num_chunks_to_fill + 1
        total_calls = calls_per_mode * len(modes)

        print(f"{YELLOW}[Warmup] Starting torch.compile warmup "
              f"(local_attn_size={local_attn_size}, "
              f"num_frame_per_block={num_fpb}, "
              f"calls_per_mode={calls_per_mode}, "
              f"modes={[m[0] for m in modes]}, "
              f"total warmup calls={total_calls})...{RESET}")

        device = self.device
        dtype = torch.bfloat16
        B = 1
        text_seq_len = 512

        dummy_text = torch.ones(B, text_seq_len, device=device, dtype=torch.long)
        dummy_text_mask = torch.ones(B, text_seq_len, device=device, dtype=torch.long)

        dummy_state = torch.zeros(B, 1, self.model.max_state_dim, device=device, dtype=dtype)
        dummy_embodiment_id = torch.zeros(B, device=device, dtype=torch.long)

        warmup_start = _time.perf_counter()
        call_idx = 0

        for mode_name, action_only, attend_video in modes:
            self.current_start_frame = 0
            self.language = None
            self.clip_feas = None
            self.ys = None
            self.kv_cache1 = None
            self.kv_cache_neg = None
            self.crossattn_cache = None
            self.crossattn_cache_neg = None
            self._history_buffer = []

            print(f"{YELLOW}[Warmup] === Mode: {mode_name} "
                  f"(action_only={action_only}, attend_video={attend_video}) ==={RESET}")

            for i in range(calls_per_mode):
                call_idx += 1
                if i == 0:
                    num_video_frames = 1
                else:
                    num_video_frames = 4

                dummy_images = torch.randint(
                    0, 256,
                    (B, num_video_frames, height, width, 3),
                    device=device, dtype=torch.uint8,
                )

                data = BatchFeature(data={
                    "images": dummy_images,
                    "text": dummy_text,
                    "text_attention_mask": dummy_text_mask,
                    "text_negative": dummy_text,
                    "text_attention_mask_negative": dummy_text_mask,
                    "state": dummy_state,
                    "embodiment_id": dummy_embodiment_id,
                })

                call_start = _time.perf_counter()
                print(f"{YELLOW}[Warmup] Call {call_idx}/{total_calls} [{mode_name}] "
                      f"(frames={num_video_frames}, "
                      f"current_start_frame={self.current_start_frame})...{RESET}")

                self.lazy_joint_video_action(
                    backbone_output=BatchFeature(data={}),
                    action_input=data,
                    action_only_inference=action_only,
                    action_attend_to_noisy_video=attend_video,
                )
                call_time = _time.perf_counter() - call_start
                print(f"{YELLOW}[Warmup] Call {call_idx}/{total_calls} [{mode_name}] "
                      f"done in {call_time:.1f}s{RESET}")

        total_time = _time.perf_counter() - warmup_start

        self.current_start_frame = 0
        self.language = None
        self.clip_feas = None
        self.ys = None
        self.kv_cache1 = None
        self.kv_cache_neg = None
        self.crossattn_cache = None
        self.crossattn_cache_neg = None
        self._history_buffer = []
        self.skip_countdown = 0

        print(f"{GREEN}[Warmup] ✓ torch.compile warmup complete! "
              f"All {total_calls} calls ({len(modes)} modes × {calls_per_mode} shapes) "
              f"compiled in {total_time:.1f}s. "
              f"Inference is now at full speed.{RESET}")

    @torch.inference_mode()
    def warmup_compile_rtc(
        self,
        height: int = 176,
        width: int = 320,
        inference_delay: int = 10,
        execution_horizon: int = 12,
        guidance_weight: float = 5.0,
        mask_schedule: str = "exponential",
    ):
        """RTC-specific torch.compile / cudagraph warmup.

        ``warmup_compile`` only drives ``lazy_joint_video_action`` (the normal path);
        it never exercises ``lazy_joint_video_action_rtc``, so the RTC method's distinct
        execution configs compile lazily during the first real steps (the 1-2s spikes).
        This runs a full current_start_frame cycle through the RTC entrypoint so every
        RTC variant is compiled/recorded upfront:

          * step 0  : 1 frame, commit  -> init (cf=0) + first RTC denoise loop
          * odd     : 4 frames, NON-commit -> reuse cache, generate at block_start
                      (== last written block; a config the normal path never hits)
          * even>0  : 4 frames, commit -> VAE-encode observed + re-cache + denoise
          * eventually cf >= local_attn_size on a commit step -> wrap / re-init

        Frame counts (1 then 4) match what the server actually feeds the head, because
        the server buffers the client's 2-frames-per-step into a 4-frame block.
        """
        import time as _time

        GREEN = "\033[92m"
        YELLOW = "\033[93m"
        RESET = "\033[0m"

        local_attn_size = self.model.local_attn_size
        num_fpb = self.num_frame_per_block
        # Each distinct cudagraph (keyed by block_start / KV-length / write-phase) must be
        # invoked at least ~2x during warmup to fully stabilize: a shape seen only ONCE gets
        # its cudagraph recorded but never replayed, so it re-records on the first real serve
        # call -> the ~3s spikes at the TOP of the KV window (e.g. block_start 6/7, which the
        # old 1-cycle+partial warmup only hit once). Run ~3 full wrap cycles so every shape --
        # including the highest block_start -- is exercised multiple times. `local_attn_size`
        # (=9) >= the real wrap period for both Option C (~8) and stride-1 (~7).
        rtc_calls = 3 * local_attn_size + 4

        print(f"{YELLOW}[Warmup-RTC] Starting RTC warmup "
              f"(local_attn_size={local_attn_size}, num_frame_per_block={num_fpb}, "
              f"rtc_calls={rtc_calls}, d={inference_delay}, s={execution_horizon}, "
              f"gw={guidance_weight})...{RESET}")

        device = self.device
        B = 1
        text_seq_len = 512
        dummy_text = torch.ones(B, text_seq_len, device=device, dtype=torch.long)
        dummy_text_mask = torch.ones(B, text_seq_len, device=device, dtype=torch.long)
        dummy_state = torch.zeros(B, 1, self.model.max_state_dim, device=device, dtype=torch.bfloat16)
        dummy_embodiment_id = torch.zeros(B, device=device, dtype=torch.long)

        # reset all RTC + KV state so we start a clean sequence.
        self.current_start_frame = 0
        self.language = None
        self.clip_feas = None
        self.ys = None
        self.kv_cache1 = None
        self.kv_cache_neg = None
        self.crossattn_cache = None
        self.crossattn_cache_neg = None
        self._history_buffer = []
        self._rtc_prev_action_norm = None
        self._rtc_last_block_start = 1

        warmup_start = _time.perf_counter()
        for i in range(rtc_calls):
            num_video_frames = 1 if i == 0 else 4
            rtc_commit = (i % 2 == 0)
            dummy_images = torch.randint(
                0, 256, (B, num_video_frames, height, width, 3),
                device=device, dtype=torch.uint8,
            )
            data = BatchFeature(data={
                "images": dummy_images,
                "text": dummy_text,
                "text_attention_mask": dummy_text_mask,
                "text_negative": dummy_text,
                "text_attention_mask_negative": dummy_text_mask,
                "state": dummy_state,
                "embodiment_id": dummy_embodiment_id,
            })
            call_start = _time.perf_counter()
            print(f"{YELLOW}[Warmup-RTC] Call {i + 1}/{rtc_calls} "
                  f"(frames={num_video_frames}, commit={rtc_commit}, "
                  f"cf={self.current_start_frame})...{RESET}")
            self.lazy_joint_video_action_rtc(
                backbone_output=BatchFeature(data={}),
                action_input=data,
                rtc_commit=rtc_commit,
                inference_delay=inference_delay,
                execution_horizon=execution_horizon,
                mask_schedule=mask_schedule,
                guidance_weight=guidance_weight,
            )
            print(f"{YELLOW}[Warmup-RTC] Call {i + 1}/{rtc_calls} done in "
                  f"{_time.perf_counter() - call_start:.1f}s{RESET}")

        total_time = _time.perf_counter() - warmup_start

        # clean up so real serving starts from a fresh sequence.
        self.current_start_frame = 0
        self.language = None
        self.clip_feas = None
        self.ys = None
        self.kv_cache1 = None
        self.kv_cache_neg = None
        self.crossattn_cache = None
        self.crossattn_cache_neg = None
        self._history_buffer = []
        self._rtc_prev_action_norm = None
        self._rtc_last_block_start = 1
        self.skip_countdown = 0

        print(f"{GREEN}[Warmup-RTC] ✓ RTC warmup complete! {rtc_calls} calls "
              f"compiled in {total_time:.1f}s. RTC inference is now at full speed.{RESET}")

    def parallelize(self, device_mesh: DeviceMesh) -> None:
        ip_mesh = device_mesh["ip"]
        self.ip_rank = ip_mesh.get_local_rank()
        self.ip_size = ip_mesh.size()
        self.ip_group = ip_mesh.get_group()

        assert self.ip_size == 1 or self.ip_size == 2, "ip_size must be 1 or 2"
        assert self.ip_rank >= 0 and self.ip_rank < self.ip_size, "ip_rank must be in [0, ip_size)"

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
