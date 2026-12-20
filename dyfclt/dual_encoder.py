"""Controlled dual RT-DETR scaffold for supplement 6.1 and module ablations.

The supplement defines the complete baseline, but does not resolve whether the
final proposal retains lateral/PAN stages. We preserve them in every variant,
using the same FPN CSP weights and positional encoding. This is an explicit
reconstruction choice, not a claim of recovered author topology.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .frequency import DFCA
from .sse import SSE
from .vendor.hybrid_encoder import HybridEncoder, CSPRepLayer


class DualRTDETREncoder(nn.Module):
    def __init__(self, hidden_dim=256, use_dfca=False, use_sse=False,
                 use_fref=True, num_bands=3, band_temperature=.01,
                 sse_reduction=4, sse_kernel_size=3, dfca_hidden_dim=None,
                 dfca_gate_groups=1, dfca_correlation_normalization="none",
                 dfca_correlation_eps=1e-4):
        super().__init__()
        custom_dfca = (isinstance(dfca_gate_groups, bool)
                       or not isinstance(dfca_gate_groups, int)
                       or dfca_gate_groups != 1
                       or dfca_correlation_normalization != "none"
                       or dfca_correlation_eps != 1e-4)
        if not use_dfca and custom_dfca:
            raise ValueError("Nondefault DFCA gate/correlation options require use_dfca=True")
        self.use_dfca = bool(use_dfca)
        self.use_sse = bool(use_sse)
        self.use_fref = bool(use_sse and use_fref)
        self.rgb_encoder = HybridEncoder(hidden_dim=hidden_dim, eval_spatial_size=None)
        self.thermal_encoder = HybridEncoder(hidden_dim=hidden_dim, eval_spatial_size=None)
        self.modal_fusion = nn.ModuleList(
            CSPRepLayer(2 * hidden_dim, hidden_dim) for _ in range(3))
        # Additions must not shift initialization of the shared decoder or each
        # other. All layers are constructed on CPU; preserve its RNG separately.
        with torch.random.fork_rng(devices=[]):
            self.rgb_dfca = nn.ModuleList(
                DFCA(hidden_dim, num_bands, band_temperature, inner_channels=dfca_hidden_dim,
                     gate_groups=dfca_gate_groups,
                     correlation_normalization=dfca_correlation_normalization,
                     correlation_eps=dfca_correlation_eps)
                for _ in range(2 if use_dfca else 0))
            self.thermal_dfca = nn.ModuleList(
                DFCA(hidden_dim, num_bands, band_temperature, inner_channels=dfca_hidden_dim,
                     gate_groups=dfca_gate_groups,
                     correlation_normalization=dfca_correlation_normalization,
                     correlation_eps=dfca_correlation_eps)
                for _ in range(2 if use_dfca else 0))
        def build_sse():
            # Consume the same initialization draws even in IBS-only ablations,
            # then remove the unused kernel. Later IBS modules keep identical
            # initial weights; no discarded parameter remains registered.
            module = SSE(hidden_dim, sse_reduction, sse_kernel_size,
                         fusion_block=nn.Identity(), use_fref=True)
            if not use_fref:
                module.use_fref = False
                module.kernel_predictor = None
            return module

        with torch.random.fork_rng(devices=[]):
            self.rgb_sse = nn.ModuleList(build_sse() for _ in range(2 if use_sse else 0))
            self.thermal_sse = nn.ModuleList(build_sse() for _ in range(2 if use_sse else 0))

    @staticmethod
    def _project_and_attend(encoder, feats):
        projected = [layer(feat) for layer, feat in zip(encoder.input_proj, feats)]
        if encoder.num_encoder_layers > 0:
            for index, level in enumerate(encoder.use_encoder_idx):
                height, width = projected[level].shape[-2:]
                tokens = projected[level].flatten(2).permute(0, 2, 1)
                # Preserve official positional ordering for every ablation.
                position = encoder.build_2d_sincos_position_embedding(
                    width, height, encoder.hidden_dim, encoder.pe_temperature).to(tokens.device)
                memory = encoder.encoder[index](tokens, pos_embed=position)
                projected[level] = memory.permute(0, 2, 1).reshape(
                    -1, encoder.hidden_dim, height, width).contiguous()
        return projected

    @staticmethod
    def _pan(encoder, inner):
        outputs = [inner[0]]
        for stage in range(len(inner) - 1):
            down = encoder.downsample_convs[stage](outputs[-1])
            outputs.append(encoder.pan_blocks[stage](torch.cat((down, inner[stage + 1]), dim=1)))
        return outputs

    def forward(self, rgb_feats, thermal_feats):
        if not self.use_dfca and not self.use_sse:
            rgb = self.rgb_encoder(rgb_feats)
            thermal = self.thermal_encoder(thermal_feats)
            mask_logits = []
        else:
            rgb = self._project_and_attend(self.rgb_encoder, rgb_feats)
            thermal = self._project_and_attend(self.thermal_encoder, thermal_feats)
            rgb_inner, thermal_inner = [rgb[-1]], [thermal[-1]]
            mask_logits = []
            for stage, level in enumerate((1, 0)):
                rgb_high = self.rgb_encoder.lateral_convs[stage](rgb_inner[0])
                thermal_high = self.thermal_encoder.lateral_convs[stage](thermal_inner[0])
                # PAN consumes these lateral-transformed skip tensors upstream.
                rgb_inner[0], thermal_inner[0] = rgb_high, thermal_high
                rgb_low, thermal_low = rgb[level], thermal[level]
                if self.use_dfca:
                    # Both directions see the original same-level pair.
                    rgb_low, thermal_low = (
                        self.rgb_dfca[level](thermal[level], rgb[level]),
                        self.thermal_dfca[level](rgb[level], thermal[level]))
                if self.use_sse:
                    # Identity fusion inside SSE exposes Eq.15's concatenated
                    # input. The baseline CSP remains registered only once.
                    rgb_input, rgb_mask = self.rgb_sse[level](rgb_low, rgb_high)
                    thermal_input, thermal_mask = self.thermal_sse[level](thermal_low, thermal_high)
                    mask_logits.extend((rgb_mask, thermal_mask))
                else:
                    rgb_input = torch.cat((F.interpolate(rgb_high, scale_factor=2., mode='nearest'), rgb_low), dim=1)
                    thermal_input = torch.cat((F.interpolate(thermal_high, scale_factor=2., mode='nearest'), thermal_low), dim=1)
                rgb_inner.insert(0, self.rgb_encoder.fpn_blocks[stage](rgb_input))
                thermal_inner.insert(0, self.thermal_encoder.fpn_blocks[stage](thermal_input))
            rgb = self._pan(self.rgb_encoder, rgb_inner)
            thermal = self._pan(self.thermal_encoder, thermal_inner)
        fused = [block(torch.cat((r, t), dim=1))
                 for block, r, t in zip(self.modal_fusion, rgb, thermal)]
        return fused, mask_logits
