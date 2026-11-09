"""Asset resolution and real loader dispatch, with model/GPU dependencies mocked."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy  # Import extension modules before temporary sys.modules patches.
from omegaconf import OmegaConf

from groot.vla.utils.inference_paths import resolve_inference_paths


ROOT = Path(__file__).resolve().parents[1]
WAN_FILES = (
    "models_t5_umt5-xxl-enc-bf16.pth",
    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
    "Wan2.1_VAE.pth",
)


def module(name, **attrs):
    result = ModuleType(name)
    result.__dict__.update(attrs)
    return result


def import_source(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def model_config():
    return {"backbone_cfg": {}, "action_dim": 80, "action_horizon": 32,
            "action_head_cfg": {"config": {
                "train_architecture": "full", "skip_component_loading": True,
                "diffusion_model_cfg": {"diffusion_model_pretrained_path": "/saved/wan"},
                "text_encoder_cfg": {"text_encoder_pretrained_path": "/saved/text.pth"},
                "image_encoder_cfg": {"image_encoder_pretrained_path": "/saved/image.pth"},
                "vae_cfg": {"vae_pretrained_path": "/saved/vae.pth"}}}}


class PathResolutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old_cwd = Path.cwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.old_cwd)

    def test_default_local_tokenizer_only_replaces_public_identifier(self):
        original = {"tokenizer_path": "google/umt5-xxl", "transforms": [
            {"tokenizer_path": "${tokenizer_path}"},
            {"tokenizer_path": "/custom/tokenizer"},
            {"tokenizer_path": "other/model"}], "model": model_config()}
        self.assertEqual(resolve_inference_paths(original, environ={}), original)
        Path("checkpoints/umt5-xxl").mkdir(parents=True)
        resolved = resolve_inference_paths(original, environ={})
        self.assertEqual(resolved["tokenizer_path"], "checkpoints/umt5-xxl")
        self.assertEqual(resolved["transforms"], original["transforms"])
        self.assertEqual(resolved["model"], original["model"])
        self.assertEqual(original["tokenizer_path"], "google/umt5-xxl")

    def test_explicit_missing_directory_or_component_does_not_fall_back(self):
        for name in ("WAN_CKPT_DIR", "TOKENIZER_DIR"):
            with self.subTest(name=name), self.assertRaisesRegex(FileNotFoundError, name):
                resolve_inference_paths(model_config(), environ={name: "/missing/override"})
        Path("wan").mkdir()
        with self.assertRaisesRegex(FileNotFoundError, "required component"):
            resolve_inference_paths(model_config(), environ={"WAN_CKPT_DIR": "wan"})
        # A prequantized snapshot already contains the component weights.
        resolved = resolve_inference_paths(model_config(), environ={"WAN_CKPT_DIR": "wan"},
                                           require_wan_files=False)
        self.assertEqual(resolved["action_head_cfg"]["config"]["vae_cfg"]["vae_pretrained_path"],
                         "wan/Wan2.1_VAE.pth")


class LoaderDispatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.scratch = Path(self.temp.name)
        self.old_cwd = Path.cwd()
        os.chdir(self.scratch)
        self.addCleanup(os.chdir, self.old_cwd)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

        class Config:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

            def to_dict(self):
                return copy.deepcopy(self.__dict__)

            @classmethod
            def from_dict(cls, config):
                return cls(**config)

        class Transform:
            def __init__(self, tokenizer_path):
                self.tokenizer_path = tokenizer_path

            def set_metadata(self, metadata):
                pass

            def eval(self):
                pass

        dist = module("torch.distributed", get_rank=lambda: 0, is_initialized=lambda: False)
        self.torch = module("torch", Tensor=type("Tensor", (), {}), dtype=type,
                            bfloat16="bf16", distributed=dist, __version__="mock",
                            cuda=SimpleNamespace(empty_cache=lambda: None),
                            load=Mock(return_value={"state_dict": {}}),
                            save=lambda payload, path: Path(path).write_bytes(b"mock snapshot"))
        self.quantize = Mock()
        stubs = {
            "torch": self.torch, "torch.distributed": dist,
            "torch.distributed.device_mesh": module("torch.distributed.device_mesh", DeviceMesh=object),
            "transformers": module("transformers", PretrainedConfig=Config, PreTrainedModel=object,
                                   AutoConfig=Mock(), AutoModel=Mock()),
            "transformers.feature_extraction_utils": module("transformers.feature_extraction_utils", BatchFeature=dict),
            "tree": module("tree"),
            "safetensors": module("safetensors"),
            "safetensors.torch": module("safetensors.torch", load_file=Mock(return_value={})),
            "accelerate": module("accelerate", init_empty_weights=lambda **kw: contextlib.nullcontext()),
            "gymnasium": module("gymnasium", Env=object),
            "tianshou": module("tianshou"),
            "tianshou.data": module("tianshou.data", Batch=dict),
            "tianshou.policy": module("tianshou.policy", BasePolicy=object),
            "groot.vla.data.schema": module("groot.vla.data.schema", EmbodimentTag=object,
                DatasetMetadata=SimpleNamespace(model_validate=lambda data: data)),
            "groot.vla.data.transform": module("groot.vla.data.transform", ComposedModalityTransform=Transform),
            "groot.vla.model.we_dream.modules.fp8_quantization": module(
                "groot.vla.model.we_dream.modules.fp8_quantization",
                quantize_dit_streaming=self.quantize, quantize_embedding_int8=Mock()),
            "torchao": module("torchao", __version__="mock"),
            "inference_test_components": module("inference_test_components", Transform=Transform),
        }
        self.enterContext(patch.dict(sys.modules, stubs))
        base = import_source("inference_test_base_vla", "groot/vla/model/we_dream/base_vla.py")
        self.addCleanup(sys.modules.pop, "inference_test_base_vla", None)

        class TinyVLA(base.VLA):
            # Exercise the actual loaders, replacing only tensor/model operations.
            def __init__(self, config):
                self.config = config
                self.action_head = SimpleNamespace(train_architecture="full", model=object(),
                    text_encoder=SimpleNamespace(token_embedding=SimpleNamespace(padding_idx=None)))

            def state_dict(self):
                return {}

            def load_state_dict(self, *args, **kwargs):
                return [], []

            def named_parameters(self):
                return []

            named_buffers = named_parameters

            def eval(self):
                return self

            def requires_grad_(self, *args):
                return self

            def to(self, *args, **kwargs):
                return self

            def post_initialize(self):
                pass

            def parallelize(self, **kwargs):
                pass

        self.model_cls = TinyVLA
        sys.modules["inference_test_components"].TinyVLA = TinyVLA
        self.policy = import_source("inference_test_policy", "groot/vla/model/n1_5/sim_policy.py")
        self.addCleanup(sys.modules.pop, "inference_test_policy", None)
        self.model_dir = self.scratch / "model"
        (self.model_dir / "experiment_cfg").mkdir(parents=True)
        (self.model_dir / "config.json").write_text(json.dumps(model_config()))
        (self.model_dir / "model.safetensors").touch()
        (self.model_dir / "experiment_cfg/metadata.json").write_text('{"g1": {}}')
        OmegaConf.save(OmegaConf.create({
            "model": {"_target_": "inference_test_components.TinyVLA.from_pretrained"},
            "tokenizer_path": "google/umt5-xxl", "eval_bf16": True,
            "transforms": {"g1": {"_target_": "inference_test_components.Transform",
                                    "tokenizer_path": "${tokenizer_path}"}},
            "modality_configs": {"g1": {"video": {"eval_delta_indices": [0]}}},
        }), self.model_dir / "experiment_cfg/conf.yaml")

    def set_asset_overrides(self, *, with_weights=True):
        wan = self.scratch / "custom-wan"
        tokenizer = self.scratch / "custom-tokenizer"
        wan.mkdir(exist_ok=True)
        tokenizer.mkdir(exist_ok=True)
        if with_weights:
            for name in WAN_FILES:
                (wan / name).touch()
        os.environ.update(WAN_CKPT_DIR=str(wan), TOKENIZER_DIR=str(tokenizer))
        return wan, tokenizer

    def make_policy(self, **kwargs):
        return self.policy.GrootSimPolicy(SimpleNamespace(value="g1"), str(self.model_dir), "cpu", **kwargs)

    def test_ordinary_fp8_and_prequant_apply_overrides_before_model_and_transform(self):
        wan, tokenizer = self.set_asset_overrides()
        saved_files = {path: path.read_bytes() for path in self.model_dir.rglob("*") if path.is_file()}
        for mode, kwargs in (("ordinary", {}), ("fp8", {"quantize": "dynamic"}),
                             ("prequant", {"prequant_path": "snapshot.pt"})):
            with self.subTest(mode=mode):
                if mode == "prequant":
                    for name in WAN_FILES:
                        (wan / name).unlink()
                policy = self.make_policy(**kwargs)
                ah = policy.trained_model.config.action_head_cfg["config"]
                self.assertEqual(ah["diffusion_model_cfg"]["diffusion_model_pretrained_path"], str(wan))
                self.assertEqual(ah["text_encoder_cfg"]["text_encoder_pretrained_path"], str(wan / WAN_FILES[0]))
                self.assertEqual(ah["image_encoder_cfg"]["image_encoder_pretrained_path"], str(wan / WAN_FILES[1]))
                self.assertEqual(ah["vae_cfg"]["vae_pretrained_path"], str(wan / WAN_FILES[2]))
                self.assertEqual(policy.eval_transform.tokenizer_path, str(tokenizer))
        self.assertEqual(self.quantize.call_count, 1)
        self.torch.load.assert_called_once_with("snapshot.pt", map_location="cpu", mmap=True, weights_only=False)
        self.assertEqual(saved_files, {path: path.read_bytes() for path in saved_files})

    def test_local_default_reaches_transform_and_model_overrides_are_retained(self):
        Path("checkpoints/umt5-xxl").mkdir(parents=True)
        policy = self.make_policy(model_config_overrides=["action_dim=123"])
        self.assertEqual(policy.eval_transform.tokenizer_path, "checkpoints/umt5-xxl")
        self.assertEqual(policy.trained_model.config.action_dim, 123)
        self.assertEqual(policy.trained_model.config.action_head_cfg, model_config()["action_head_cfg"])

    def test_custom_tokenizer_is_preserved_and_lora_receives_config_overrides(self):
        Path("checkpoints/umt5-xxl").mkdir(parents=True)
        cfg_path = self.model_dir / "experiment_cfg/conf.yaml"
        train_cfg = OmegaConf.load(cfg_path)
        train_cfg.tokenizer_path = "/custom/tokenizer"
        train_cfg.save_lora_only = True
        OmegaConf.save(train_cfg, cfg_path)
        policy = self.make_policy(model_config_overrides=["action_dim=123"])
        self.assertEqual(policy.eval_transform.tokenizer_path, "/custom/tokenizer")
        self.assertEqual(policy.trained_model.config.action_dim, 123)
        self.assertFalse(policy.trained_model.config.action_head_cfg["config"]["skip_component_loading"])

    def test_prequant_export_uses_same_loader_and_custom_component_paths(self):
        wan, _ = self.set_asset_overrides()
        exporter = import_source("inference_test_export", "scripts/tools/export_prequant.py")
        self.addCleanup(sys.modules.pop, "inference_test_export", None)
        loaded = []
        original = self.model_cls.from_pretrained

        def record_load(*args, **kwargs):
            model = original(*args, **kwargs)
            loaded.append(model)
            return model

        with patch.object(self.model_cls, "from_pretrained", side_effect=record_load), \
             patch.object(sys, "argv", ["export_prequant.py", "--model-path", str(self.model_dir), "--device", "cpu"]):
            exporter.main()
        self.assertEqual(loaded[0].config.action_head_cfg["config"]["vae_cfg"]["vae_pretrained_path"],
                         str(wan / "Wan2.1_VAE.pth"))
        self.assertTrue((self.model_dir / "prequant/prequant_dynamic.pt").is_file())
        self.quantize.assert_called_once()


if __name__ == "__main__":
    unittest.main()
