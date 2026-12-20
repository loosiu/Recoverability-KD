#!/usr/bin/env python3
"""Finalize an evidence-only reference manifest from frozen MINIMA edge JSONs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def additional_geometry(points):
    """Original 640x512 policy: <=16 confidence-ranked spatially distributed points."""
    import cv2

    if len(points) < 6:
        return dict(passed=False, points=len(points))
    a = np.asarray([p["current"] for p in points], np.float64)
    b = np.asarray([p["previous"] for p in points], np.float64)
    homography, mask = cv2.findHomography(
        a, b, cv2.RANSAC, 3, maxIters=3000, confidence=0.999
    )
    if homography is None:
        return dict(passed=False, points=len(points))
    mask = mask.ravel().astype(bool)

    def cells(values):
        return len(
            {(min(3, int(x * 4 / 640)), min(3, int(y * 4 / 512))) for x, y in values}
        )

    n = int(mask.sum())
    ca, cb = cells(a[mask]), cells(b[mask])
    return dict(
        passed=n >= 6 and n / len(points) >= 0.6 and min(ca, cb) >= 4,
        points=len(points),
        inliers=n,
        inlier_ratio=n / len(points),
        current_grid_cells=ca,
        previous_grid_cells=cb,
    )


def classify(edge):
    modalities = edge["modalities"]
    if any(info["passed"] for info in modalities.values()):
        return "basic_support"
    if any(
        additional_geometry(info["points"])["passed"] for info in modalities.values()
    ):
        return "additional_geometry"
    return "current_only"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--annotations", type=Path, required=True, help="Original train_thermal.json"
    )
    p.add_argument("--edges", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    names = sorted(
        im["file_name"] for im in json.loads(args.annotations.read_text())["images"]
    )
    rows = [
        dict(
            file_name=names[0],
            has_previous="false",
            previous_file_name="",
            acceptance="current_only",
        )
    ]
    for previous, current in zip(names, names[1:]):
        path = args.edges / f"{Path(previous).stem}_{Path(current).stem}.json"
        edge = json.loads(path.read_text())
        if (edge["previous"], edge["current"]) != (previous, current):
            raise ValueError("Edge candidate identity mismatch")
        reason = classify(edge)
        keep = reason != "current_only"
        rows.append(
            dict(
                file_name=current,
                has_previous=str(keep).lower(),
                previous_file_name=previous if keep else "",
                acceptance=reason,
            )
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
