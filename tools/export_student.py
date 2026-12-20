#!/usr/bin/env python3
"""Export an EMA-only deployment checkpoint, without optimizer, RNG or local paths."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import hashlib
    import json
    import torch
    from tools.release_utils import select_student_weights

    if args.output.exists():
        raise FileExistsError(args.output)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = deepcopy(state["config"])
    cfg["model"]["pretrained"] = False
    cfg["train"]["output_dir"] = f'outputs/exported_seed{cfg["seed"]}'
    for split, options in cfg["data"].items():
        if not isinstance(options, dict):
            continue
        if "ann_file" in options:
            options["ann_file"] = f"data/prepared/annotations/{split}.json"
        if "image_root" in options:
            options["image_root"] = f"data/prepared/{split}"

    def reject_absolute_paths(value):
        if isinstance(value, dict):
            for v in value.values():
                reject_absolute_paths(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                reject_absolute_paths(v)
        elif isinstance(value, (str, Path)) and Path(value).is_absolute():
            raise ValueError(
                "Unrecognized absolute path in source config; sanitize it explicitly before export"
            )

    reject_absolute_paths(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        seed=cfg["seed"],
        epoch=state["epoch"] + 1,
        global_step=state["global_step"],
        checkpoint_selection="source Student EMA; source selection unspecified",
        source_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    )
    torch.save(
        dict(
            model=select_student_weights(state, "ema"),
            config=cfg,
            category_ids=state["category_ids"],
            export_metadata=metadata,
            evaluation_weights="model",
        ),
        args.output,
    )
    metadata.update(
        file=args.output.name,
        bytes=args.output.stat().st_size,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
    )
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
