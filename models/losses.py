"""RT-DETR detection criterion used by the current-pair and temporal branches."""

from .rtdetr.matcher import HungarianMatcher
from .rtdetr.rtdetr_criterion import SetCriterion


def build_criterion(num_classes, **legacy_mask_options):
    """Retain the original matching costs and VFL/L1/GIoU loss weights."""
    known = {"mask_weight", "alpha", "beta", "gamma", "eps"}
    unknown = set(legacy_mask_options) - known
    if unknown:
        raise TypeError(f"Unknown loss options: {sorted(unknown)}")
    if legacy_mask_options.get("mask_weight", 0.0) != 0.0:
        raise ValueError(
            "This detector does not use the legacy segmentation-mask objective"
        )
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    matcher = HungarianMatcher(
        {"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
    )
    return SetCriterion(
        matcher,
        {"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2},
        ["vfl", "boxes"],
        alpha=0.75,
        gamma=2.0,
        num_classes=num_classes,
    )
