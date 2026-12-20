"""Portable release contracts, independent of the local research filesystem."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from tools.prepare_data import prepare
from tools.release_utils import portable_config, select_student_weights

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "raw"
        for split in ["train", "val"]:
            images = [
                dict(id=i, file_name=f"{i:05}.jpg", height=32, width=32)
                for i in range(2)
            ]
            data = dict(
                images=images,
                annotations=[
                    dict(
                        id=1,
                        image_id=0,
                        category_id=0,
                        bbox=[1, 2, 3, 4],
                        area=12,
                        iscrowd=0,
                        uncertain=0,
                    )
                ],
                categories=[dict(id=0, name="person")],
            )
            for modality in ["visible", "thermal"]:
                folder = source / split / modality
                folder.mkdir(parents=True)
                for im in images:
                    Image.new("RGB", (32, 32)).save(folder / im["file_name"])
            (source / f"{split}_thermal.json").write_text(json.dumps(data))
        manifest = root / "pairs.csv"
        manifest.write_text(
            "file_name,has_previous,previous_file_name,acceptance\n"
            "00000.jpg,false,,current_only\n00001.jpg,true,00000.jpg,basic_support\n"
        )
        return source, manifest

    def test_preparation_preserves_labels_and_exact_reference_decisions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, manifest = self.fixture(root)
            prepare(raw, root / "prepared", manifest)
            original = json.loads((raw / "train_thermal.json").read_text())
            actual = json.loads((root / "prepared/annotations/train.json").read_text())
            self.assertEqual(original["annotations"], actual["annotations"])
            self.assertEqual(original["categories"], actual["categories"])
            self.assertTrue(actual["images"][1]["has_previous"])
            self.assertEqual(actual["images"][1]["previous_file_name"], "00000.jpg")
            self.assertEqual(
                json.loads((root / "prepared/annotations/val.json").read_text()),
                json.loads((raw / "val_thermal.json").read_text()),
            )
            self.assertEqual(
                (root / "prepared/train/thermal/00001.jpg").resolve(),
                (raw / "train/thermal/00001.jpg").resolve(),
            )

    def test_reference_mismatch_and_existing_output_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, manifest = self.fixture(root)
            out = root / "prepared"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                prepare(raw, out, manifest)
            manifest.write_text(
                "file_name,has_previous,previous_file_name,acceptance\n"
                "00000.jpg,true,00001.jpg,basic_support\n00001.jpg,false,,current_only\n"
            )
            with self.assertRaises(ValueError):
                prepare(raw, root / "bad", manifest)
            self.assertFalse((root / "bad").exists())

    def test_official_visible_infrared_archive_layout_is_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, manifest = self.fixture(root)
            for split in ("train", "val"):
                for modality, archive_name in (
                    ("visible", "visible"),
                    ("thermal", "infrared"),
                ):
                    destination = raw / archive_name / "images" / split
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    (raw / split / modality).rename(destination)
            prepare(raw, root / "prepared", manifest)
            self.assertEqual(
                (root / "prepared/train/thermal/00001.jpg").resolve(),
                (raw / "infrared/images/train/00001.jpg").resolve(),
            )

    def test_public_manifest_counts(self):
        with (ROOT / "datasets/reference_manifest.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4900)
        self.assertEqual(sum(r["has_previous"] == "true" for r in rows), 4245)
        self.assertEqual(
            sum(r["acceptance"] == "additional_geometry" for r in rows), 365
        )

    def test_config_paths_are_explicit_and_no_kd_changes_only_kd(self):
        cfg = portable_config(
            ROOT / "configs/full.yaml", Path("/tmp/prepared"), 4, Path("/tmp/run")
        )
        self.assertEqual(cfg["seed"], 4)
        self.assertEqual(cfg["data"]["val"]["image_root"], "/tmp/prepared/val")
        self.assertEqual(cfg["train"]["output_dir"], "/tmp/run")
        self.assertTrue(str(cfg["model"]["pretrained"]).startswith(str(ROOT)))

    def test_checkpoint_selection_requires_ema_when_requested(self):
        self.assertEqual(
            select_student_weights({"model": {"test": 1}}, "auto"), {"test": 1}
        )
        self.assertEqual(
            select_student_weights(
                {"model": {"test": 1}, "ema": {"module": {"test": 2}}}, "auto"
            ),
            {"test": 2},
        )
        with self.assertRaises(ValueError):
            select_student_weights({"model": {}}, "ema")


if __name__ == "__main__":
    unittest.main()
