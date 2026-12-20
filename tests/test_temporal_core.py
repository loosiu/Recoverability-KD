import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from models.temporal.distillation import gaussian_masks, target_guided_l1, select_cross_view
from datasets.temporal import TemporalDataset, temporal_collate


class DistillationTests(unittest.TestCase):
    def test_tiny_box_has_nonzero_finite_l2_normalized_mask(self):
        targets = [{"boxes": torch.tensor([[0.51, 0.51, 0.0001, 0.0002]])}]
        mask = gaussian_masks(targets, (4, 5), torch.device("cpu"))
        self.assertTrue(torch.isfinite(mask).all())
        self.assertAlmostEqual(float(mask.norm()), 1.0, places=5)
        self.assertEqual(
            float(
                gaussian_masks(
                    [{"boxes": torch.empty(0, 4)}], (4, 5), torch.device("cpu")
                ).sum()
            ),
            0.0,
        )

    def test_tfd_target_is_detached(self):
        s = torch.randn(1, 4, 4, 5, requires_grad=True)
        t = torch.randn_like(s, requires_grad=True)
        loss = target_guided_l1(s, t, [{"boxes": torch.tensor([[0.5, 0.5, 0.1, 0.1]])}])
        loss.backward()
        self.assertIsNotNone(s.grad)
        self.assertIsNone(t.grad)

    def test_cross_view_selection_preserves_each_query_target_identity(self):
        views = []
        for view in range(2):
            q = torch.arange(12.0).reshape(1, 6, 2) + view * 100
            views.append(
                dict(initial=q, reference=torch.zeros(1, 6, 4), decoded=q + 1000)
            )
        selected = select_cross_view(views)
        self.assertEqual(selected["initial"].shape, (1, 6, 2))
        self.assertTrue(
            torch.equal(
                selected["decoded"] - selected["initial"], torch.full((1, 6, 2), 1000.0)
            )
        )
        self.assertEqual(int((selected["initial"][0, :, 0] >= 100).sum()), 3)


class DataTests(unittest.TestCase):
    def test_same_geometry_and_compact_history_without_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for mod in ["visible", "thermal"]:
                (root / mod).mkdir()
                array = np.random.default_rng(0).integers(
                    0, 255, (64, 80, 3), dtype=np.uint8
                )
                for i in range(2):
                    Image.fromarray(array).save(root / mod / f"{i:05d}.png")
            coco = {
                "images": [
                    dict(
                        id=i,
                        file_name=f"{i:05d}.png",
                        width=80,
                        height=64,
                        has_previous=bool(i),
                        previous_file_name="00000.png" if i else None,
                    )
                    for i in range(2)
                ],
                "annotations": [],
                "categories": [{"id": 0, "name": "person"}],
            }
            path = root / "train.json"
            path.write_text(json.dumps(coco))
            ds = TemporalDataset(
                path,
                root,
                image_size=(32, 64),
                training=True,
                categories=["person"],
                crop_prob=1.0,
                flip_prob=1.0,
            )
            sample = ds[1]
            self.assertTrue(torch.equal(sample[0], sample[3]))
            self.assertTrue(torch.equal(sample[1], sample[4]))
            first = ds[0]
            self.assertIsNone(first[3])
            self.assertIsNone(first[4])
            batch = temporal_collate([first, sample])
            self.assertEqual(batch[3].shape, (1, 3, 32, 64))
            self.assertEqual(batch[5].tolist(), [1])
            empty = temporal_collate([first, first])
            self.assertEqual(empty[3].shape[0], 0)


if __name__ == "__main__":
    unittest.main()
