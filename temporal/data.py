"""Compact explicit previous-frame references with identical augmentation."""

from pathlib import Path
import random

from PIL import Image, ImageOps
import torch

from detector.data import PairedCocoDataset


class TemporalDataset(PairedCocoDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        named = {im["file_name"] for im in self.images}
        for im in self.images:
            if type(im.get("has_previous")) is not bool:
                raise ValueError("Explicit boolean has_previous required")
            previous = im.get("previous_file_name")
            if im["has_previous"]:
                if previous not in named or previous >= im["file_name"]:
                    raise ValueError("History must be an earlier frame in this split")
            elif previous is not None:
                raise ValueError("Disabled reference must be null")

    def __getitem__(self, index):
        rgb, thermal, target = super().__getitem__(index)
        record = self.images[index]
        if not record["has_previous"]:
            return rgb, thermal, target, None, None
        transform = target["transform"]
        out_h, out_w = self.image_size
        sx, sy = float(transform[0, 0]), float(transform[1, 1])
        cw, ch = round(out_w / abs(sx)), round(out_h / sy)
        left = (
            round(-float(transform[0, 2]) / sx)
            if sx > 0
            else round(float(transform[0, 2]) / abs(sx) - cw)
        )
        top = round(-float(transform[1, 2]) / sy)
        previous = []
        for path in self._pair_paths(record["previous_file_name"]):
            with Image.open(path) as image:
                image = image.convert("RGB")
                if tuple(reversed(image.size)) != tuple(target["orig_size"].tolist()):
                    raise ValueError("History image size differs")
                image = image.crop((left, top, left + cw, top + ch))
                if sx < 0:
                    image = ImageOps.mirror(image)
                image = image.resize((out_w, out_h), Image.Resampling.BILINEAR)
                previous.append(self._tensor(image))
        return rgb, thermal, target, *previous


def temporal_collate(samples):
    rgb, thermal, targets, pr, pt = zip(*samples)
    indices = [i for i, p in enumerate(pr) if p is not None]
    shape = (0,) + tuple(rgb[0].shape)
    return (
        torch.stack(rgb),
        torch.stack(thermal),
        list(targets),
        torch.stack([pr[i] for i in indices]) if indices else rgb[0].new_empty(shape),
        (
            torch.stack([pt[i] for i in indices])
            if indices
            else thermal[0].new_empty(shape)
        ),
        torch.tensor(indices, dtype=torch.long),
    )
