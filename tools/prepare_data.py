#!/usr/bin/env python3
"""Add the released reference decisions to a user-supplied COCO dataset."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def safe_name(name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Expected a plain image filename: {name!r}")
    return name


def image_source(raw_root, split, modality, name):
    """Accept a prepared split layout or the official visible/infrared archive layout."""
    raw_root = Path(raw_root)
    name = safe_name(name)
    archive_modality = {"visible": "visible", "thermal": "infrared"}[modality]
    candidates = (
        raw_root / split / modality / name,
        raw_root / archive_modality / "images" / split / name,
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Image missing from supported layouts: " + " or ".join(map(str, candidates))
    )


def prepare(
    raw_root, output, manifest=ROOT / "datasets/reference_manifest.csv", copy_images=False
):
    raw_root, output, manifest = (
        Path(raw_root).resolve(),
        Path(output).absolute(),
        Path(manifest),
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    documents = {
        split: json.loads((raw_root / f"{split}_thermal.json").read_text())
        for split in ("train", "val")
    }
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    decisions = {r["file_name"]: r for r in rows}
    images = documents["train"]["images"]
    names = sorted(safe_name(im["file_name"]) for im in images)
    if (
        len(names) != len(set(names))
        or len(rows) != len(decisions)
        or set(decisions) != set(names)
    ):
        raise ValueError(
            "Manifest must contain exactly one row for each training image"
        )
    previous = {name: names[i - 1] for i, name in enumerate(names) if i}
    train = deepcopy(documents["train"])
    for im in train["images"]:
        row = decisions[im["file_name"]]
        if row["has_previous"] not in ("true", "false"):
            raise ValueError("has_previous must be true or false")
        keep = row["has_previous"] == "true"
        ref = row["previous_file_name"]
        if (keep and ref != previous.get(im["file_name"])) or (not keep and ref):
            raise ValueError(f'Invalid reference for {im["file_name"]}')
        im.update(has_previous=keep, previous_file_name=ref if keep else None)
    prepared = dict(train=train, val=documents["val"])
    sources = []
    for split, doc in prepared.items():
        for im in doc["images"]:
            name = safe_name(im["file_name"])
            for modality in ("visible", "thermal"):
                source = image_source(raw_root, split, modality, name)
                sources.append((source, Path(split) / modality / name))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Build atomically: a missing image or malformed reference cannot leave a usable partial dataset.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as folder:
        staging = Path(folder) / "dataset"
        (staging / "annotations").mkdir(parents=True)
        for split, doc in prepared.items():
            (staging / "annotations" / f"{split}.json").write_text(
                json.dumps(doc) + "\n"
            )
        for source, relative in sources:
            dest = staging / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            if copy_images:
                shutil.copyfile(source, dest)
            else:
                dest.symlink_to(source)
        report = dict(
            images={k: len(v["images"]) for k, v in prepared.items()},
            reference_groups=dict(Counter(r["acceptance"] for r in rows)),
            manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            annotations_unchanged=True,
            validation_references=False,
        )
        (staging / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
        staging.rename(output)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "data/prepared")
    p.add_argument(
        "--manifest", type=Path, default=ROOT / "datasets/reference_manifest.csv"
    )
    p.add_argument("--copy-images", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            prepare(args.raw_root, args.output, args.manifest, args.copy_images),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
