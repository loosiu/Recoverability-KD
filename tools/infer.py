#!/usr/bin/env python3
"""Predict from one current RGB–Thermal pair; no reference frames needed."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--rgb", type=Path, required=True)
    p.add_argument("--thermal", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from tools.release_utils import load_student
    from detector.runtime import postprocess

    model, cfg, categories = load_student(args.checkpoint)
    size = tuple(cfg["data"]["image_size"])
    originals = [Image.open(f).convert("RGB") for f in (args.rgb, args.thermal)]
    if originals[0].size != originals[1].size:
        raise ValueError("RGB and Thermal dimensions must match")
    tensors = [
        torch.from_numpy(
            np.asarray(im.resize((size[1], size[0]), Image.Resampling.BILINEAR)).copy()
        )
        .permute(2, 0, 1)
        .float()
        .div(255)
        .unsqueeze(0)
        .to(args.device)
        for im in originals
    ]
    with torch.no_grad():
        outputs = model.to(args.device)(*tensors)
    w, h = originals[1].size
    target = dict(orig_size=torch.tensor([h, w]), image_id=torch.tensor(0))
    records = postprocess(outputs, [target], categories, score_threshold=args.threshold)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "predictions.json").write_text(json.dumps(records, indent=2) + "\n")
    # Labels live in Thermal coordinates; never draw them on unregistered RGB.
    canvas = originals[1].copy()
    draw = ImageDraw.Draw(canvas)
    names = {0: "person", 1: "rider", 2: "crowd"}
    for r in records:
        x, y, bw, bh = r["bbox"]
        draw.rectangle((x, y, x + bw, y + bh), outline="#0adb99", width=2)
        draw.text(
            (x, max(0, y - 12)),
            f'{names.get(r["category_id"], r["category_id"])} {r["score"]:.2f}',
            fill="#0adb99",
        )
    canvas.save(args.output / "thermal_predictions.png")
    print(f"{len(records)} predictions saved to {args.output}")


if __name__ == "__main__":
    main()
