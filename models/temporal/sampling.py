"""Direct/alternative temporal coordinates with per-location D/A/null selection."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def compose_routes(current_to_other, other_temporal, past_to_current_modality):
    return current_to_other @ other_temporal @ past_to_current_modality


def coordinate_lattice(shape, device, dtype):
    h, w = shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((xx, yy), -1).reshape(-1, 2)


def key_lattice(shape, native_shape, device, dtype):
    h, w = shape
    nh, nw = native_shape
    yy, xx = torch.meshgrid(
        torch.linspace(0, nh - 1, h, device=device, dtype=dtype),
        torch.linspace(0, nw - 1, w, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((xx, yy), -1).reshape(-1, 2)


def sample_coordinates(values, coordinates):
    """B,Q,2 native feature coordinates -> B,Q,C values (pixel centers)."""
    h, w = values.shape[-2:]
    grid = (coordinates + 0.5) / coordinates.new_tensor([w, h]) * 2 - 1
    return (
        F.grid_sample(
            values, grid.unsqueeze(2), align_corners=False, padding_mode="zeros"
        )
        .squeeze(-1)
        .transpose(1, 2)
    )


class RecoverabilitySampler(nn.Module):
    def __init__(
        self,
        channels=256,
        match_dim=32,
        key_grid=(16, 20),
        selector_width=32,
        temperature=0.1,
    ):
        super().__init__()
        self.key_grid = key_grid
        self.temperature = temperature
        self.direct_projection = nn.ModuleList(
            nn.Conv2d(channels, match_dim, 1, bias=False) for _ in range(2)
        )
        self.cross_projection = nn.ModuleList(
            nn.Conv2d(channels, match_dim, 1, bias=False) for _ in range(2)
        )
        # Common initialization is not a claim of RGB/T registration.
        for layer in list(self.direct_projection)[1:] + list(self.cross_projection):
            layer.load_state_dict(self.direct_projection[0].state_dict())
        self.selectors = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels * 3 + 6, selector_width, 1),
                nn.ReLU(),
                nn.Conv2d(selector_width, 3, 1),
            )
            for _ in range(2)
        )
        self.output = nn.ModuleList(
            nn.Conv2d(channels, channels, 1, bias=False) for _ in range(2)
        )
        for head in self.selectors:
            nn.init.normal_(head[-1].weight, std=0.001)
            head[-1].bias.data.copy_(torch.tensor([0.0, 0.0, 1.0]))
        for layer in self.output:
            nn.init.normal_(layer.weight, std=0.001)

    def _prob(self, a, b):
        return ((a @ b.transpose(-1, -2)) / self.temperature).softmax(-1)

    def _tokens(self, x, shape=None):
        if shape is not None:
            x = F.interpolate(x, size=shape, mode="bilinear", align_corners=True)
        return F.normalize(x.flatten(2).transpose(1, 2), dim=-1, eps=1e-6)

    def _read(self, current, past, direct, alternate, shape, branch, detach_selector):
        b, c, h, w = current.shape
        anchors = key_lattice(shape, (h, w), current.device, current.dtype)
        dxy = direct @ anchors
        axy = alternate @ anchors
        # Same value tensor for D and A. The other modality supplies positions only.
        hd = sample_coordinates(past, dxy)
        ha = sample_coordinates(past, axy)
        entropy = lambda p: -(p * p.clamp_min(1e-8).log()).sum(-1) / max(
            math.log(p.shape[-1]), 1.0
        )
        distance = (dxy - axy).norm(dim=-1) / max(math.hypot(w, h), 1.0)
        stats = torch.stack(
            (
                direct.amax(-1),
                alternate.amax(-1),
                entropy(direct),
                entropy(alternate),
                distance,
                F.cosine_similarity(hd, ha, dim=-1, eps=1e-6),
            ),
            dim=-1,
        )
        inputs = (
            torch.cat((current.flatten(2).transpose(1, 2), hd, ha, stats), -1)
            .transpose(1, 2)
            .reshape(b, -1, h, w)
        )
        if detach_selector:
            inputs = inputs.detach()
        logits = self.selectors[branch](inputs).flatten(2).transpose(1, 2)
        gates = logits.softmax(-1)
        residual = gates[..., :1] * hd + gates[..., 1:2] * ha
        output = current + self.output[branch](
            residual.transpose(1, 2).reshape(b, c, h, w)
        )
        debug = dict(
            direct_probability=direct,
            alternate_probability=alternate,
            direct_coordinates=dxy,
            alternate_coordinates=axy,
            direct_values=hd,
            alternate_values=ha,
            gates=gates,
            logits=logits,
            feature_shape=(h, w),
            key_shape=shape,
        )
        return output, debug

    def forward(
        self,
        rgb,
        thermal,
        past_rgb,
        past_thermal,
        return_debug=False,
        detach_selector=False,
        match_corruption=None,
        value_masks=None,
    ):
        h, w = rgb.shape[-2:]
        shape = (min(h, self.key_grid[0]), min(w, self.key_grid[1]))
        images = [rgb, thermal, past_rgb, past_thermal]
        dr = [self.direct_projection[i % 2](x) for i, x in enumerate(images)]
        cr = [self.cross_projection[i % 2](x) for i, x in enumerate(images)]
        # Descriptor-only intervention; never a selection label or head input flag.
        for i, modality in enumerate(["rgb", "thermal"]):
            if match_corruption in [modality, "both"]:
                dr[i] = torch.randn_like(dr[i])
        dense = [self._tokens(x) for x in dr[:2]]
        coarse = [self._tokens(x, shape) for x in dr]
        cdense = [self._tokens(x) for x in cr[:2]]
        ccoarse = [self._tokens(x, shape) for x in cr]
        rt = self._prob(cdense[0], ccoarse[1])
        tr = self._prob(cdense[1], ccoarse[0])
        rtime = self._prob(coarse[0], coarse[2])
        ttime = self._prob(coarse[1], coarse[3])
        past_tr = self._prob(ccoarse[3], ccoarse[2])
        past_rt = self._prob(ccoarse[2], ccoarse[3])
        alternative = [
            compose_routes(rt, ttime, past_tr),
            compose_routes(tr, rtime, past_rt),
        ]
        direct = [self._prob(dense[i], coarse[i + 2]) for i in range(2)]
        values = [past_rgb, past_thermal]
        if value_masks is not None:
            values = [x * mask for x, mask in zip(values, value_masks)]
        results = [
            self._read(
                images[i],
                values[i],
                direct[i],
                alternative[i],
                shape,
                i,
                detach_selector,
            )
            for i in range(2)
        ]
        debug = [x[1] for x in results]
        if return_debug:
            return results[0][0], results[1][0], debug
        gates = torch.stack([d["gates"].mean((0, 1)) for d in debug]).mean(0).detach()
        return (
            results[0][0],
            results[1][0],
            dict(
                gate_direct=gates[0], gate_alternate=gates[1], null_probability=gates[2]
            ),
        )


class TemporalPyramid(nn.Module):
    def __init__(self, levels=3, **options):
        super().__init__()
        self.levels = nn.ModuleList(
            RecoverabilitySampler(**options) for _ in range(levels)
        )

    def forward(self, rgb, thermal, past_rgb, past_thermal):
        output = [
            layer(*features)
            for layer, features in zip(
                self.levels, zip(rgb, thermal, past_rgb, past_thermal)
            )
        ]
        metrics = {
            k: torch.stack([x[2][k] for x in output]).mean() for k in output[0][2]
        }
        return [x[0] for x in output], [x[1] for x in output], metrics
