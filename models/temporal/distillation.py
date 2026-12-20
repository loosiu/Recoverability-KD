"""V2I TFD/CQD: explicit RT-DETR and tiny-box numerical adaptations."""

import math
import torch
from torch.nn import functional as F


def gaussian_masks(targets, shape, device):
    h, w = shape
    xx = torch.arange(w + 1, device=device, dtype=torch.float32) / w
    yy = torch.arange(h + 1, device=device, dtype=torch.float32) / h
    masks = []
    for target in targets:
        heat = torch.zeros(h, w, device=device)
        for cx, cy, bw, bh in target["boxes"].detach().to(device):
            sx = (bw / 6).clamp_min(1e-8)
            sy = (bh / 6).clamp_min(1e-8)
            xlo = torch.maximum(xx[:-1], cx - bw / 2)
            xhi = torch.minimum(xx[1:], cx + bw / 2)
            ylo = torch.maximum(yy[:-1], cy - bh / 2)
            yhi = torch.minimum(yy[1:], cy + bh / 2)
            gx = (
                torch.erf((xhi - cx) / (math.sqrt(2) * sx))
                - torch.erf((xlo - cx) / (math.sqrt(2) * sx))
            ).clamp_min(0)
            gy = (
                torch.erf((yhi - cy) / (math.sqrt(2) * sy))
                - torch.erf((ylo - cy) / (math.sqrt(2) * sy))
            ).clamp_min(0)
            # Integral of a unit-height Gaussian, not a size-normalized PDF.
            heat = torch.maximum(
                heat, gy[:, None] * gx[None, :] * (sx * sy * math.pi / 2)
            )
        masks.append(heat / heat.norm().clamp_min(1e-12))
    return torch.stack(masks).unsqueeze(1)


def target_guided_l1(student, teacher, targets):
    mask = gaussian_masks(targets, student.shape[-2:], student.device)
    return ((student - teacher.detach()).abs() * mask).mean()


def select_cross_view(views):
    n = views[0]["initial"].shape[1] // len(views)
    selected = {key: [] for key in ["initial", "reference", "decoded"]}
    for view in views:
        index = torch.randperm(view["initial"].shape[1], device=view["initial"].device)[
            :n
        ]
        for key in selected:
            selected[key].append(view[key][:, index].detach())
    return {key: torch.cat(value, dim=1) for key, value in selected.items()}


def capture_detector(model, call):
    cache = {}
    handles = []

    def initial(module, args):
        cache["initial"] = args[0]
        cache["reference"] = args[1]
        cache["memory"] = args[2]
        cache["shapes"] = args[3]
        cache["starts"] = args[4]

    def decoded(module, args, output):
        cache["decoded"] = output

    handles.append(model.decoder.decoder.register_forward_pre_hook(initial))
    handles.append(model.decoder.decoder.layers[-1].register_forward_hook(decoded))
    for name in ["rgb", "thermal"]:

        def projected(module, args, output, key=name):
            cache[key] = output

        encoder = getattr(model.encoder, name + "_encoder")
        handles.append(encoder.input_proj[-1].register_forward_hook(projected))
    try:
        output = call()
    finally:
        for handle in handles:
            handle.remove()
    # Keep only normal object queries, never noisy GT-derived denoising queries.
    if output.get("dn_meta") is not None:
        count = output["dn_meta"]["dn_num_split"][0]
        for key in ["initial", "reference", "decoded"]:
            cache[key] = cache[key][:, count:]
    return output, cache


def decode_cross_queries(student, cache, selection):
    decoded = []

    def hook(module, args, output):
        decoded.append(output)

    root = student.decoder
    handle = root.decoder.layers[-1].register_forward_hook(hook)
    try:
        root.decoder(
            selection["initial"],
            selection["reference"],
            cache["memory"],
            cache["shapes"],
            cache["starts"],
            root.dec_bbox_head,
            root.dec_score_head,
            root.query_pos_head,
        )
    finally:
        handle.remove()
    return (
        1 - F.cosine_similarity(decoded[-1], selection["decoded"].detach(), dim=-1)
    ).mean()
