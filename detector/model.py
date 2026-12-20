"""Current-pair Dual-stream RT-DETR used by both Teacher and Student."""

from pathlib import Path

import torch
from torch import nn

from .dual_encoder import DualRTDETREncoder
from .vendor.presnet import PResNet, donwload_url
from .vendor.rtdetr_decoder import RTDETRTransformer


class DualStreamRTDETR(nn.Module):
    def __init__(
        self,
        num_classes,
        hidden_dim=256,
        num_queries=300,
        num_decoder_layers=6,
        num_denoising=100,
        pretrained=False,
    ):
        super().__init__()
        if hidden_dim % 8:
            raise ValueError("hidden_dim must be divisible by 8")
        self.rgb_backbone = PResNet(
            depth=50,
            variant="d",
            return_idx=[1, 2, 3],
            freeze_at=0,
            freeze_norm=True,
            pretrained=False,
        )
        self.thermal_backbone = PResNet(
            depth=50,
            variant="d",
            return_idx=[1, 2, 3],
            freeze_at=0,
            freeze_norm=True,
            pretrained=False,
        )
        if pretrained:
            if isinstance(pretrained, (str, Path)):
                path = Path(pretrained)
                if not path.is_absolute():
                    path = Path(__file__).resolve().parents[1] / path
                if not path.is_file():
                    raise FileNotFoundError(f"Backbone checkpoint not found: {path}")
                state = torch.load(path, map_location="cpu")
            elif pretrained is True:
                weight_dir = Path(__file__).resolve().parents[1] / "weights"
                weight_dir.mkdir(exist_ok=True)
                state = torch.hub.load_state_dict_from_url(
                    donwload_url[50], model_dir=str(weight_dir), map_location="cpu"
                )
            else:
                raise TypeError("pretrained must be False, True, or a checkpoint path")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.rgb_backbone.load_state_dict(state, strict=True)
            self.thermal_backbone.load_state_dict(state, strict=True)
        self.encoder = DualRTDETREncoder(hidden_dim)
        self.decoder = RTDETRTransformer(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            feat_channels=[hidden_dim] * 3,
            feat_strides=[8, 16, 32],
            num_decoder_layers=num_decoder_layers,
            num_denoising=num_denoising,
        )

    def forward(self, rgb, thermal, targets=None):
        if (
            rgb.ndim != 4
            or thermal.ndim != 4
            or rgb.shape[1] != 3
            or thermal.shape[1] != 3
        ):
            raise ValueError("rgb and thermal must be NCHW tensors with 3 channels")
        if rgb.shape[-2] % 32 or rgb.shape[-1] % 32:
            raise ValueError("image height and width must be divisible by 32")
        if rgb.shape != thermal.shape:
            raise ValueError("rgb and thermal tensors must have the same shape")
        features = self.encoder(self.rgb_backbone(rgb), self.thermal_backbone(thermal))
        tokens = sum(feat.shape[-2] * feat.shape[-1] for feat in features)
        if self.decoder.num_queries > tokens:
            raise ValueError(
                f"num_queries={self.decoder.num_queries} exceeds {tokens} feature tokens"
            )
        if self.training and self.decoder.num_denoising > 0 and targets is None:
            raise ValueError("targets are required during training with denoising")
        return self.decoder(features, targets)


def build_detector(config):
    """Build the detector, accepting disabled options in historical checkpoints.

    Old releases stored options for unrelated experiments in their config even
    when those modules were disabled. Only metadata for the same dual-stream
    architecture is accepted; enabled alternatives cannot be loaded silently.
    """
    options = dict(config)
    if options.pop("architecture", "dual_rtdetr") != "dual_rtdetr":
        raise ValueError("This release supports only the Dual-stream RT-DETR detector")
    for name in ("use_dfca", "use_sse", "pan"):
        if options.pop(name, False):
            raise ValueError(f"Checkpoint uses an unsupported detector module: {name}")
    for name in (
        "use_fref",
        "num_bands",
        "band_temperature",
        "sse_reduction",
        "sse_kernel_size",
        "dfca_hidden_dim",
        "dfca_gate_groups",
        "dfca_correlation_normalization",
        "dfca_correlation_eps",
    ):
        options.pop(name, None)
    return DualStreamRTDETR(**options)
