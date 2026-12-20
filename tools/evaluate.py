#!/usr/bin/env python3
"""Evaluate a current-pair Student with the benchmark tiny-object protocol."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--weights", choices=["auto", "ema", "model"], default="auto")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/prepared")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import torch
    from tools.release_utils import load_student
    from detector.data import PairedCocoDataset
    from detector.runtime import make_loader, evaluate

    model, cfg, categories = load_student(args.checkpoint, args.config, args.weights)
    ann = args.data_root / "annotations" / f"{args.split}.json"
    dataset = PairedCocoDataset(
        ann,
        args.data_root / args.split,
        image_size=tuple(cfg["data"]["image_size"]),
        training=False,
        categories=cfg["data"]["val"]["categories"],
    )
    if dataset.category_ids != categories:
        raise ValueError("Dataset category mapping differs from checkpoint")
    loader = make_loader(dataset, args.batch_size, args.workers, False)
    metrics = evaluate(
        model.to(args.device),
        loader,
        torch.device(args.device),
        ann,
        categories,
        args.output,
        protocol="rgbtdroneperson",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
