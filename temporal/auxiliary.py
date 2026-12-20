"""Known-transform supervision only; synthetic references never supply temporal KD."""

import torch
from torch.nn import functional as F
from .sampling import coordinate_lattice, sample_coordinates


def transform_points(points, affine, image_shape):
    h, w = image_shape
    center = points.new_tensor([(w - 1) / 2, (h - 1) / 2])
    return (points - center) * affine[:, None, :1] + center + affine[:, None, 1:]


def warp_reference(image, affine):
    """Forward transform p_ref=s*(p_now-center)+center+(tx,ty), image pixels."""
    b, c, h, w = image.shape
    xy = coordinate_lattice((h, w), image.device, image.dtype)[None].expand(b, -1, -1)
    center = image.new_tensor([(w - 1) / 2, (h - 1) / 2])
    source = (xy - center - affine[:, None, 1:]) / affine[:, None, :1] + center
    grid = (source + 0.5) / source.new_tensor([w, h]) * 2 - 1
    return F.grid_sample(
        image, grid.reshape(b, h, w, 2), align_corners=False, padding_mode="zeros"
    )


def feature_ground_truth(feature_shape, image_shape, affine):
    h, w = feature_shape
    ih, iw = image_shape
    xy = coordinate_lattice((h, w), affine.device, affine.dtype)[None].expand(
        len(affine), -1, -1
    )
    scale = affine.new_tensor([iw / w, ih / h])
    image_xy = (xy + 0.5) * scale - 0.5
    reference = transform_points(image_xy, affine, image_shape)
    truth = (reference + 0.5) / scale - 0.5
    valid = (truth >= 0).all(-1) & (truth <= truth.new_tensor([w - 1, h - 1])).all(-1)
    return truth, valid


def size_normalizers(targets, feature_shape, image_shape, thermal):
    h, w = feature_shape
    ih, iw = image_shape
    stride = max(ih / h, iw / w)
    result = torch.full(
        (len(targets), h * w), float(stride), device=targets[0]["boxes"].device
    )
    if not thermal:
        return result
    xy = coordinate_lattice((h, w), result.device, result.dtype)
    image_xy = (xy + 0.5) * result.new_tensor([iw / w, ih / h]) - 0.5
    assigned = torch.zeros_like(result, dtype=torch.bool)
    for i, target in enumerate(targets):
        # Thermal boxes only. Include every intersecting cell, including sub-stride objects.
        for cx, cy, bw, bh in target["boxes"].detach():
            center = result.new_tensor([cx * iw, cy * ih])
            wh = result.new_tensor([bw * iw, bh * ih])
            intersects = (
                (image_xy - center).abs()
                <= wh / 2 + result.new_tensor([iw / w, ih / h]) / 2
            ).all(-1)
            normalizer = max(float((wh.prod()).sqrt()), stride)
            # Smallest overlapping object is most conservative; background stays stride.
            old = result[i, intersects]
            result[i, intersects] = torch.where(
                ~assigned[i, intersects],
                old.new_tensor(normalizer),
                old.clamp(max=normalizer),
            )
            assigned[i, intersects] = True
    return result


def selection_labels(
    direct_error,
    alternate_error,
    available,
    threshold=0.5,
    direct_available=None,
    alternate_available=None,
):
    with torch.no_grad():
        da = available if direct_available is None else available & direct_available
        aa = (
            available
            if alternate_available is None
            else available & alternate_available
        )
        good_d = (direct_error.detach() <= threshold) & da
        good_a = (alternate_error.detach() <= threshold) & aa
        return torch.where(good_d, 0, torch.where(good_a, 1, 2)).long()


def correspondence_nll(probability, truth, valid, key_shape, feature_shape):
    """Bilinear distribution targets on the endpoint-covering coarse lattice."""
    h, w = feature_shape
    kh, kw = key_shape
    xy = truth * truth.new_tensor([(kw - 1) / max(w - 1, 1), (kh - 1) / max(h - 1, 1)])
    xy = torch.maximum(
        xy.new_zeros(()), torch.minimum(xy, xy.new_tensor([kw - 1, kh - 1]))
    )
    lo = xy.floor().long()
    hi = torch.minimum(lo + 1, lo.new_tensor([kw - 1, kh - 1]))
    frac = xy - lo
    total = probability.new_zeros(valid.shape)
    for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        ix = hi[..., 0] if dx else lo[..., 0]
        iy = hi[..., 1] if dy else lo[..., 1]
        weight = (frac[..., 0] if dx else 1 - frac[..., 0]) * (
            frac[..., 1] if dy else 1 - frac[..., 1]
        )
        total -= (
            weight
            * probability.gather(-1, (iy * kw + ix).unsqueeze(-1))
            .squeeze(-1)
            .clamp_min(1e-8)
            .log()
        )
    return total[valid].mean() if bool(valid.any()) else probability.sum() * 0


def balanced_selection_loss(logits, labels):
    flat = labels.flatten()
    counts = torch.bincount(flat, minlength=3).to(logits.dtype)
    weights = torch.where(counts > 0, 1 / counts.clamp_min(1), torch.zeros_like(counts))
    return F.cross_entropy(logits.reshape(-1, 3), flat, weight=weights)


def auxiliary_losses(debug, affine, targets, image_shape, value_masks, threshold=0.5):
    correspondence = []
    selection = []
    counts = affine.new_zeros(3)
    correct = affine.new_zeros(())
    errors = []
    for branch, d in enumerate(debug):
        shape = d["feature_shape"]
        truth, valid = feature_ground_truth(shape, image_shape, affine)
        scale = affine.new_tensor(
            [image_shape[1] / shape[1], image_shape[0] / shape[0]]
        )
        normalizer = size_normalizers(targets, shape, image_shape, thermal=branch == 1)
        de = ((d["direct_coordinates"] - truth) * scale).norm(dim=-1) / normalizer
        ae = ((d["alternate_coordinates"] - truth) * scale).norm(dim=-1) / normalizer
        available = valid & (
            sample_coordinates(value_masks[branch], truth).squeeze(-1) > 0.99
        )
        da = (
            sample_coordinates(
                value_masks[branch], d["direct_coordinates"].detach()
            ).squeeze(-1)
            > 0.99
        )
        aa = (
            sample_coordinates(
                value_masks[branch], d["alternate_coordinates"].detach()
            ).squeeze(-1)
            > 0.99
        )
        labels = selection_labels(de, ae, available, threshold, da, aa)
        correspondence.extend(
            correspondence_nll(
                d[path + "_probability"], truth, valid, d["key_shape"], shape
            )
            for path in ["direct", "alternate"]
        )
        selection.append(balanced_selection_loss(d["logits"], labels))
        counts += torch.bincount(labels.flatten(), minlength=3)
        correct += (d["logits"].detach().argmax(-1) == labels).sum()
        if bool(valid.any()):
            errors.extend([de[valid].detach().mean(), ae[valid].detach().mean()])
    metrics = dict(
        label_counts=counts.detach().cpu().int().tolist(),
        selection_accuracy=float(correct / counts.sum().clamp_min(1)),
        direct_error=float(torch.stack(errors[::2]).mean()) if errors else 0.0,
        alternate_error=float(torch.stack(errors[1::2]).mean()) if errors else 0.0,
    )
    return torch.stack(correspondence).mean(), torch.stack(selection).mean(), metrics


def synthetic_reference(rgb, thermal, scale_range=(0.9, 1.1), translation=0.08):
    b, _, h, w = rgb.shape
    scale = torch.empty(b, device=rgb.device).uniform_(*scale_range)
    shift = (
        (torch.rand(b, 2, device=rgb.device) * 2 - 1)
        * rgb.new_tensor([w, h])
        * translation
    )
    affine = torch.cat((scale[:, None], shift), -1)
    return warp_reference(rgb, affine), warp_reference(thermal, affine), affine


def reference_masks(features, erase, affine, image_shape):
    # Known image padding is unavailable too; frozen BN/CNN outputs there need not be zero.
    inverse = torch.cat((1 / affine[:, :1], -affine[:, 1:] / affine[:, :1]), -1)
    masks = []
    for feature in features:
        shape = feature.shape[-2:]
        _, valid = feature_ground_truth(shape, image_shape, inverse)
        masks.append(valid.reshape(len(affine), 1, *shape).to(feature.dtype))
    if erase:
        # Erase actual value features, separately from descriptors. No availability flag reaches the head.
        for mask in masks:
            h, w = mask.shape[-2:]
            rh = max(1, round(h * 0.4))
            rw = max(1, round(w * 0.4))
            y = int(torch.randint(max(h - rh + 1, 1), (1,), device=mask.device))
            x = int(torch.randint(max(w - rw + 1, 1), (1,), device=mask.device))
            mask[..., y : y + rh, x : x + rw] = 0
    return masks
