"""Deployment export must preserve the source recipe and honest selection metadata."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import yaml

from tools.export_student import main

ROOT = Path(__file__).resolve().parents[1]


class ExportTests(unittest.TestCase):
    def export(self, folder):
        cfg = yaml.safe_load((ROOT / "configs/no_kd.yaml").read_text())
        cfg["data"]["image_size"] = [256, 320]
        cfg["train"]["output_dir"] = "/private/run"
        for split in ("train", "val"):
            cfg["data"][split]["ann_file"] = f"/private/{split}.json"
            cfg["data"][split]["image_root"] = f"/private/{split}"
        source = folder / "last.pth"
        output = folder / "student.pth"
        state = dict(
            model={"x": torch.tensor([1.0])},
            ema={"module": {"x": torch.tensor([2.0])}},
            config=cfg,
            epoch=19,
            global_step=49000,
            category_ids=[0, 1, 2],
        )
        torch.save(state, source)
        with patch(
            "sys.argv",
            ["export_student", "--checkpoint", str(source), "--output", str(output)],
        ):
            with redirect_stdout(io.StringIO()):
                main()
        return cfg, torch.load(output, map_location="cpu", weights_only=False)

    def test_export_keeps_source_preprocessing_and_kd_recipe(self):
        with tempfile.TemporaryDirectory() as folder:
            before, after = self.export(Path(folder))
            self.assertEqual(
                after["config"]["data"]["image_size"], before["data"]["image_size"]
            )
            self.assertEqual(after["config"]["distillation"], before["distillation"])
            self.assertEqual(after["model"]["x"].tolist(), [2.0])
            self.assertNotIn("/private/", str(after["config"]))

    def test_last_checkpoint_export_does_not_claim_best_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            _, after = self.export(Path(folder))
            self.assertNotIn(
                "best validation",
                after["export_metadata"]["checkpoint_selection"].lower(),
            )


if __name__ == "__main__":
    unittest.main()
