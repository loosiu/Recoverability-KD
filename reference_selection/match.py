#!/usr/bin/env python3
"""Frozen MINIMA-RoMa screening adapter; external model source and weights required."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def maps_from_symmetric(warp, confidence, height, width):
    from torch.nn import functional as F

    if warp.ndim != 3 or warp.shape[-1] != 4 or warp.shape[1] % 2:
        raise ValueError("Expected a symmetric RoMa warp Hx(2W)x4")
    half = warp.shape[1] // 2

    def grid(t):
        return F.interpolate(
            t.permute(2, 0, 1)[None].float(),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1)

    def conf(t):
        return F.interpolate(
            t[None, None].float(),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[:, 0]

    return (
        grid(warp[:, :half, 2:]),
        grid(warp[:, half:, :2]),
        conf(confidence[:, :half]),
        conf(confidence[:, half:]),
    )


def sample_points(result):
    import numpy as np

    support = result["support_mask"][0].cpu().numpy()
    conf = result["min_confidence"][0].cpu().numpy()
    grid = result["forward_grid"][0].cpu().numpy()
    h, w = support.shape
    points = []
    for gy in range(4):
        for gx in range(4):
            y0, y1, x0, x1 = (
                gy * h // 4,
                (gy + 1) * h // 4,
                gx * w // 4,
                (gx + 1) * w // 4,
            )
            local = np.where(support[y0:y1, x0:x1], conf[y0:y1, x0:x1], -1)
            if local.max() < 0:
                continue
            yy, xx = np.unravel_index(local.argmax(), local.shape)
            y, x = y0 + int(yy), x0 + int(xx)
            endpoint = (grid[y, x] + 1) * np.array([w / 2, h / 2]) - 0.5
            points.append(
                dict(
                    current=[x, y],
                    previous=endpoint.tolist(),
                    confidence=float(conf[y, x]),
                )
            )
    return points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--roma-source", type=Path, required=True)
    p.add_argument("--minima-weights", type=Path, required=True)
    p.add_argument("--dinov2-weights", type=Path, required=True)
    p.add_argument(
        "--output", type=Path, required=True, help="Fresh screening directory"
    )
    p.add_argument(
        "--device",
        default="cuda:0",
        help="Device in this process; set CUDA_VISIBLE_DEVICES externally",
    )
    p.add_argument("--support-fraction", type=float, default=0.15)
    args = p.parse_args()
    import numpy as np
    from PIL import Image
    import torch
    from reference_selection.native_metrics import (
        POLICY,
        direction_metrics,
        serial_metrics,
    )
    from tools.prepare_data import image_source

    if args.output.exists():
        raise FileExistsError(
            "Use a fresh output to avoid mixing matcher versions or thresholds"
        )
    if not 0 < args.support_fraction <= 1:
        raise ValueError("support fraction must be in (0,1]")
    sys.path.insert(0, str(args.roma_source.resolve()))
    from romatch import roma_outdoor

    torch.set_num_threads(4)
    torch.manual_seed(0)
    np.random.seed(0)
    policy = dict(POLICY, min_support_fraction=args.support_fraction)
    model = roma_outdoor(
        device=args.device,
        weights=torch.load(args.minima_weights, map_location="cpu", weights_only=True),
        dinov2_weights=torch.load(
            args.dinov2_weights, map_location="cpu", weights_only=True
        ),
        coarse_res=(560, 560),
        upsample_res=(864, 864),
    )
    model.symmetric = True
    model.eval().requires_grad_(False)
    for vit in model.encoder.dinov2_vitl14:
        vit.eval().requires_grad_(False)
    names = sorted(
        im["file_name"]
        for im in json.loads((args.raw_root / "train_thermal.json").read_text())[
            "images"
        ]
    )
    if len(names) != len(set(names)) or any(Path(n).name != n for n in names):
        raise ValueError("Expected unique plain image filenames")
    edges = args.output / "edges"
    edges.mkdir(parents=True)
    registry = dict(
        policy=policy,
        native_hw=[512, 640],
        coarse_hw=[560, 560],
        fine_hw=[864, 864],
        symmetric=True,
        weights_sha256=hashlib.sha256(args.minima_weights.read_bytes()).hexdigest(),
        dinov2_sha256=hashlib.sha256(args.dinov2_weights.read_bytes()).hexdigest(),
    )
    (args.output / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    with torch.inference_mode():
        for i, (previous, current) in enumerate(zip(names, names[1:]), 1):
            edge = dict(previous=previous, current=current, modalities={})
            for modality in ("visible", "thermal"):
                with Image.open(
                    image_source(args.raw_root, "train", modality, current)
                ) as im:
                    now = im.convert("RGB")
                with Image.open(
                    image_source(args.raw_root, "train", modality, previous)
                ) as im:
                    past = im.convert("RGB")
                if now.size != (640, 512) or past.size != (640, 512):
                    raise ValueError(
                        "The released screening geometry is for native 640x512 images"
                    )
                warp, confidence = model.match(now, past, device=args.device)
                forward, reverse, fc, rc = maps_from_symmetric(
                    warp, confidence, 512, 640
                )
                a = direction_metrics(forward, reverse, fc, rc, policy)
                b = direction_metrics(reverse, forward, rc, fc, policy)
                edge["modalities"][modality] = dict(
                    passed=a["passed"] and b["passed"],
                    current_to_previous=serial_metrics(a),
                    previous_to_current=serial_metrics(b),
                    points=sample_points(a),
                )
            dest = edges / f"{Path(previous).stem}_{Path(current).stem}.json"
            dest.write_text(json.dumps(edge, allow_nan=False) + "\n")
            if i % 10 == 0 or i == len(names) - 1:
                print(
                    json.dumps(
                        dict(processed=i, total=len(names) - 1, current=current)
                    ),
                    flush=True,
                )
    (args.output / "completed.json").write_text(
        json.dumps(dict(edges=len(names) - 1)) + "\n"
    )


if __name__ == "__main__":
    main()
