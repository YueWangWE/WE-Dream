"""CPU regressions for the vendored latent action encoder's inference lifetime."""
import gc
from pathlib import Path
import sys
import unittest
import weakref

import torch


LAM_ROOT = Path(__file__).resolve().parents[1] / "external" / "lam_project"
sys.path.insert(0, str(LAM_ROOT))
from lam.modules.lam import LatentActionModel


class LatentActionEncodeTests(unittest.TestCase):
    def make_model(self):
        return LatentActionModel(
            in_dim=3,
            model_dim=8,
            latent_dim=3,
            patch_size=2,
            enc_blocks=1,
            dec_blocks=1,
            num_heads=2,
        )

    def test_repeated_eval_encode_preserves_outputs_and_releases_latents(self):
        torch.manual_seed(123)
        model = self.make_model().eval()
        original_state = {key: value.clone() for key, value in model.state_dict().items()}
        probe = torch.randn(1, 3, 4, 4, 3)
        with torch.no_grad():
            reference = {
                key: value.clone() for key, value in model.encode(probe).items()
            }
            for batch_size, frames in [(1, 2), (2, 3), (1, 4)]:
                outputs = model.encode(torch.randn(batch_size, frames, 4, 4, 3))
                self.assertEqual(set(outputs), {"patches", "z_rep", "z_mu", "z_var"})
                self.assertEqual(outputs["z_mu"].shape, (batch_size * (frames - 1), 3))
                self.assertEqual(outputs["z_var"].shape, outputs["z_mu"].shape)
                self.assertEqual(outputs["z_rep"].shape, (batch_size, frames - 1, 1, 3))
                torch.testing.assert_close(outputs["z_rep"].flatten(0, 2), outputs["z_mu"])
                repeated = model.encode(probe)
                for key, expected in reference.items():
                    torch.testing.assert_close(repeated[key], expected)
                del outputs

            # A fresh model catches retention on the first call as well as later
            # calls, without relying on allocator-specific memory measurements.
            lifetime_model = self.make_model().eval()
            for _ in range(3):
                outputs = lifetime_model.encode(probe)
                latent_ref = weakref.ref(outputs["z_mu"])
                del outputs
                gc.collect()
                self.assertIsNone(latent_ref(), "encode retained an unrequested latent history")

        current_state = model.state_dict()
        self.assertEqual(set(current_state), set(original_state))
        for key, expected in original_state.items():
            torch.testing.assert_close(current_state[key], expected)
        restored = self.make_model()
        restored.load_state_dict(original_state, strict=True)
        restored.eval()
        with torch.no_grad():
            restored_outputs = restored.encode(probe)
            for key, expected in reference.items():
                torch.testing.assert_close(restored_outputs[key], expected)

    def test_training_still_samples_latents_and_backpropagates(self):
        torch.manual_seed(456)
        model = self.make_model().train()
        videos = torch.randn(1, 3, 4, 4, 3)
        first = model.encode(videos)
        second = model.encode(videos)
        torch.testing.assert_close(first["z_mu"], second["z_mu"])
        torch.testing.assert_close(first["z_var"], second["z_var"])
        self.assertFalse(torch.equal(first["z_rep"], second["z_rep"]))
        first["z_rep"].square().mean().backward()
        self.assertIsNotNone(model.fc.weight.grad)
        self.assertTrue(torch.isfinite(model.fc.weight.grad).all())
        self.assertGreater(model.fc.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
