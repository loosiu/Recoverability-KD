"""Independent RGB/Thermal hybrid encoders with per-level modality fusion."""

import torch
from torch import nn

from .vendor.hybrid_encoder import CSPRepLayer, HybridEncoder


class DualRTDETREncoder(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.rgb_encoder = HybridEncoder(hidden_dim=hidden_dim, eval_spatial_size=None)
        self.thermal_encoder = HybridEncoder(
            hidden_dim=hidden_dim, eval_spatial_size=None
        )
        self.modal_fusion = nn.ModuleList(
            CSPRepLayer(2 * hidden_dim, hidden_dim) for _ in range(3)
        )

    def forward(self, rgb_feats, thermal_feats):
        rgb = self.rgb_encoder(rgb_feats)
        thermal = self.thermal_encoder(thermal_feats)
        return [
            block(torch.cat((r, t), dim=1))
            for block, r, t in zip(self.modal_fusion, rgb, thermal)
        ]
