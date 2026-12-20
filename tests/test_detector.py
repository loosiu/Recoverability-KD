"""Backward-compatible checkpoint loading for the released dual-stream detector."""

from pathlib import Path
import tempfile
import unittest

import torch

from detector.model import build_detector
from detector.losses import build_criterion
from tools.release_utils import load_student


def model_options():
    return dict(
        num_classes=3,
        hidden_dim=32,
        num_queries=12,
        num_decoder_layers=2,
        num_denoising=4,
        pretrained=False,
    )


class DetectorTests(unittest.TestCase):
    def test_legacy_disabled_options_preserve_initialization_and_rng(self):
        legacy = dict(
            model_options(),
            architecture="dual_rtdetr",
            use_dfca=False,
            use_sse=False,
            use_fref=False,
        )
        torch.manual_seed(73)
        clean = build_detector(model_options())
        rng = torch.get_rng_state().clone()
        torch.manual_seed(73)
        migrated = build_detector(legacy)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(list(clean.state_dict()), list(migrated.state_dict()))
        for name, value in clean.state_dict().items():
            self.assertTrue(torch.equal(value, migrated.state_dict()[name]), name)

    def test_incompatible_architectures_are_rejected(self):
        for extra in [
            dict(architecture="dyfclt"),
            dict(use_dfca=True),
            dict(use_sse=True),
            dict(pan=True),
        ]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                build_detector(dict(model_options(), **extra))
        with self.assertRaises(TypeError):
            build_detector(dict(model_options(), unknown_option=True))

    def test_legacy_student_ema_checkpoint_loads_strictly(self):
        options = model_options()
        torch.manual_seed(74)
        model = build_detector(options).eval()
        rgb, thermal = torch.rand(1, 3, 64, 96), torch.rand(1, 3, 64, 96)
        with torch.no_grad():
            expected = model(rgb, thermal)
        config = dict(
            model=dict(
                options,
                architecture="dual_rtdetr",
                use_dfca=False,
                use_sse=False,
                use_fref=False,
            )
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pth"
            torch.save(
                dict(
                    config=config,
                    ema=dict(module=model.state_dict()),
                    category_ids=[0, 1, 2],
                ),
                path,
            )
            restored, recipe, categories = load_student(path)
        self.assertEqual(recipe, config)
        self.assertEqual(categories, [0, 1, 2])
        with torch.no_grad():
            actual = restored(rgb, thermal)
        for key in ["pred_logits", "pred_boxes"]:
            self.assertTrue(torch.equal(expected[key], actual[key]), key)

    def test_legacy_loss_metadata_cannot_enable_removed_mask_objective(self):
        criterion = build_criterion(3, mask_weight=0.0, alpha=0.3, beta=0.7, gamma=0.75)
        self.assertEqual(criterion.losses, ["vfl", "boxes"])
        with self.assertRaises(ValueError):
            build_criterion(3, mask_weight=1.0)
        with self.assertRaises(TypeError):
            build_criterion(3, unknown_loss=True)


if __name__ == "__main__":
    unittest.main()
