"""Jointly trained temporal Teacher and current-pair-only Student."""

from copy import deepcopy
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F

from models.detector import build_detector
from models.losses import build_criterion
from engine.training import build_optimizer
from models.temporal.sampling import TemporalPyramid
from models.temporal.auxiliary import synthetic_reference, reference_masks, auxiliary_losses
from models.temporal.distillation import (
    capture_detector,
    select_cross_view,
    decode_cross_queries,
    target_guided_l1,
)


@contextmanager
def evaluating(module):
    modes = {child: child.training for child in module.modules()}
    module.eval()
    try:
        yield
    finally:
        for child, mode in modes.items():
            child.training = mode


def projected_features(model, rgb, thermal):
    features = []
    for name, image in [("rgb", rgb), ("thermal", thermal)]:
        backbone = getattr(model, name + "_backbone")
        encoder = getattr(model.encoder, name + "_encoder")
        features.append(
            [layer(x) for layer, x in zip(encoder.input_proj, backbone(image))]
        )
    return features


def encode_projected(encoder, projected):
    # Same positional embedding order and frozen FPN/PAN as the source baseline.
    features = list(projected)
    if encoder.num_encoder_layers > 0:
        for i, level in enumerate(encoder.use_encoder_idx):
            h, w = features[level].shape[-2:]
            tokens = features[level].flatten(2).transpose(1, 2)
            pos = encoder.build_2d_sincos_position_embedding(
                w, h, encoder.hidden_dim, encoder.pe_temperature
            ).to(tokens.device)
            features[level] = (
                encoder.encoder[i](tokens, pos_embed=pos)
                .transpose(1, 2)
                .reshape(-1, encoder.hidden_dim, h, w)
                .contiguous()
            )
    inner = [features[-1]]
    for stage, level in enumerate(range(len(features) - 2, -1, -1)):
        high = encoder.lateral_convs[stage](inner[0])
        inner[0] = high
        low = features[level]
        inner.insert(
            0,
            encoder.fpn_blocks[stage](
                torch.cat(
                    (F.interpolate(high, scale_factor=2.0, mode="nearest"), low), 1
                )
            ),
        )
    outputs = [inner[0]]
    for i in range(len(inner) - 1):
        down = encoder.downsample_convs[i](outputs[-1])
        outputs.append(encoder.pan_blocks[i](torch.cat((down, inner[i + 1]), 1)))
    return outputs


def detect_projected(model, rgb, thermal, targets=None):
    r = encode_projected(model.encoder.rgb_encoder, rgb)
    t = encode_projected(model.encoder.thermal_encoder, thermal)
    fused = [
        layer(torch.cat((a, b), 1))
        for layer, a, b in zip(model.encoder.modal_fusion, r, t)
    ]
    return model.decoder(fused, targets)


class TrainingSystem(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.get("teacher_checkpoint") or config.get("initial_checkpoint"):
            raise ValueError(
                "Joint training forbids trained detector checkpoints; use baseline model.pretrained"
            )
        self.student = build_detector(config["model"])
        # Preserve the original Student/data CPU RNG and original frozen stem/norm policy.
        with torch.random.fork_rng(devices=[]):
            self.teacher = deepcopy(self.student)
            self.temporal = TemporalPyramid(**config.get("temporal", {}))
        self.criterion = build_criterion(
            config["model"]["num_classes"], **config.get("loss", {})
        )

    def optimizer(self):
        optimizer = build_optimizer(self.student, self.config["train"])
        teacher_optimizer = build_optimizer(self.teacher, self.config["train"])
        for original in teacher_optimizer.param_groups:
            group = dict(original)
            group["group_name"] = "teacher_" + group["group_name"]
            optimizer.add_param_group(group)
        optimizer.add_param_group(
            dict(
                params=list(self.temporal.parameters()),
                group_name="temporal",
                lr_scale=1.0,
                lr=self.config["train"]["lr"],
                weight_decay=self.config["train"]["weight_decay"],
            )
        )
        return optimizer

    def clip_gradients(self, max_norm):
        student = torch.nn.utils.clip_grad_norm_(
            self.student.parameters(), max_norm, error_if_nonfinite=True
        )
        teacher = torch.nn.utils.clip_grad_norm_(
            list(self.teacher.parameters()) + list(self.temporal.parameters()),
            max_norm,
            error_if_nonfinite=True,
        )
        return student, teacher

    def auxiliary(self, rgb, thermal, targets):
        options = self.config.get("auxiliary", {})
        with evaluating(self.teacher), torch.no_grad():
            # Both synthetic views use identical eval normalization; no BN updates.
            current = projected_features(self.teacher, rgb, thermal)
            reference_rgb, reference_thermal, affine = synthetic_reference(
                rgb,
                thermal,
                tuple(options.get("scale_range", [0.9, 1.1])),
                options.get("translation", 0.08),
            )
            reference = projected_features(
                self.teacher, reference_rgb, reference_thermal
            )
        corruption = [None, "rgb", "thermal", "both"][
            int(torch.randint(4, (1,), device=rgb.device))
        ]
        erase = bool(torch.rand((), device=rgb.device) < 0.5)
        corr = []
        select = []
        reports = []
        for level, reader in enumerate(self.temporal.levels):
            values = [reference[0][level], reference[1][level]]
            masks = reference_masks(values, erase, affine, rgb.shape[-2:])
            _, _, debug = reader(
                current[0][level].detach(),
                current[1][level].detach(),
                *values,
                return_debug=True,
                detach_selector=True,
                match_corruption=corruption,
                value_masks=masks,
            )
            c, s, report = auxiliary_losses(
                debug,
                affine,
                targets,
                rgb.shape[-2:],
                masks,
                options.get("threshold", 0.5),
            )
            corr.append(c)
            select.append(s)
            reports.append(report)
        counts = [sum(r["label_counts"][i] for r in reports) for i in range(3)]
        return (
            torch.stack(corr).mean(),
            torch.stack(select).mean(),
            dict(
                label_counts=counts,
                selection_accuracy=sum(r["selection_accuracy"] for r in reports)
                / len(reports),
                direct_error=sum(r["direct_error"] for r in reports) / len(reports),
                alternate_error=sum(r["alternate_error"] for r in reports)
                / len(reports),
            ),
        )

    def loss(self, batch, return_components=False):
        rgb, thermal, targets, past_rgb, past_thermal, indices = batch
        weights = self.config["distillation"]
        if not len(indices):
            output = self.student(rgb, thermal, targets)
            student_detection = sum(self.criterion(output, targets).values())
            teacher_output = self.teacher(rgb, thermal, targets)
            teacher_detection = sum(self.criterion(teacher_output, targets).values())
            loss = student_detection + weights["teacher"] * teacher_detection
            metrics = dict(
                student_detection=float(student_detection.detach()),
                teacher_detection=float(teacher_detection.detach()),
                teacher_count=len(targets),
                tfd=0.0,
                cqd=0.0,
                history_count=0,
                null_probability=0.0,
                gate_direct=0.0,
                gate_alternate=0.0,
                auxiliary_correspondence=0.0,
                auxiliary_selection=0.0,
                auxiliary_samples=0,
                auxiliary_labels=[0, 0, 0],
            )
            if return_components:
                return (
                    loss,
                    metrics,
                    dict(
                        student_detection=student_detection,
                        teacher_detection=teacher_detection,
                    ),
                )
            return loss, metrics
        output, student_cache = capture_detector(
            self.student, lambda: self.student(rgb, thermal, targets)
        )
        student_detection = sum(self.criterion(output, targets).values())
        valid_targets = [targets[i] for i in indices.tolist()]
        current = projected_features(self.teacher, rgb, thermal)
        previous = projected_features(self.teacher, past_rgb, past_thermal)
        with evaluating(self.teacher), torch.no_grad():
            detached_previous = [
                [f.detach() for f in modality] for modality in previous
            ]
            _, past_queries = capture_detector(
                self.teacher, lambda: detect_projected(self.teacher, *detached_previous)
            )
        history_current = [[f[indices] for f in modality] for modality in current]
        history_rgb, history_thermal, gates = self.temporal(*history_current, *previous)
        # Each current sample trains Teacher once; only verified history receives a residual.
        enhanced_rgb = [
            f.index_copy(0, indices, h) for f, h in zip(current[0], history_rgb)
        ]
        enhanced_thermal = [
            f.index_copy(0, indices, h) for f, h in zip(current[1], history_thermal)
        ]
        teacher_output, current_queries = capture_detector(
            self.teacher,
            lambda: detect_projected(
                self.teacher, enhanced_rgb, enhanced_thermal, targets
            ),
        )
        teacher_detection = sum(self.criterion(teacher_output, targets).values())
        # Ground truth is in thermal coordinates; do not assume RGB registration.
        tfd = target_guided_l1(
            student_cache["thermal"][indices],
            enhanced_thermal[-1][indices],
            valid_targets,
        )
        current_view = {
            key: current_queries[key][indices]
            for key in ["initial", "reference", "decoded"]
        }
        selection = select_cross_view([current_view, past_queries])
        valid_cache = {
            key: (value[indices] if key == "memory" else value)
            for key, value in student_cache.items()
        }
        cqd = decode_cross_queries(self.student, valid_cache, selection)
        factor = len(indices) / len(targets)
        loss = (
            student_detection
            + weights["teacher"] * teacher_detection
            + factor * (weights["tfd"] * tfd + weights["cqd"] * cqd)
        )
        corr, select, aux = self.auxiliary(
            rgb[indices[:1]], thermal[indices[:1]], valid_targets[:1]
        )
        options = self.config.get("auxiliary", {})
        loss = (
            loss
            + options.get("correspondence_weight", 0.1) * corr
            + options.get("selection_weight", 0.1) * select
        )
        metrics = dict(
            student_detection=float(student_detection.detach()),
            teacher_detection=float(teacher_detection.detach()),
            teacher_count=len(targets),
            tfd=float(tfd.detach()),
            cqd=float(cqd.detach()),
            history_count=len(indices),
            **{k: float(v) for k, v in gates.items()},
            auxiliary_correspondence=float(corr.detach()),
            auxiliary_selection=float(select.detach()),
            auxiliary_samples=1,
            auxiliary_labels=aux["label_counts"],
            auxiliary_selection_accuracy=aux["selection_accuracy"],
            auxiliary_direct_error=aux["direct_error"],
            auxiliary_alternate_error=aux["alternate_error"],
        )
        if return_components:
            return (
                loss,
                metrics,
                dict(
                    student_detection=student_detection,
                    teacher_detection=teacher_detection,
                    tfd=tfd,
                    cqd=cqd,
                    correspondence=corr,
                    selection=select,
                ),
            )
        return loss, metrics


def move_batch(batch, device, sizes=()):
    rgb, thermal, targets, past_rgb, past_thermal, indices = batch
    from engine.runtime import move_targets, resize_training_batch

    rgb = rgb.to(device)
    thermal = thermal.to(device)
    past_rgb = past_rgb.to(device)
    past_thermal = past_thermal.to(device)
    targets = move_targets(targets, device)
    indices = indices.to(device)
    rgb, thermal, targets = resize_training_batch(rgb, thermal, targets, sizes)
    if len(indices):
        past_rgb = F.interpolate(
            past_rgb, size=rgb.shape[-2:], mode="bilinear", align_corners=False
        )
        past_thermal = F.interpolate(
            past_thermal, size=rgb.shape[-2:], mode="bilinear", align_corners=False
        )
    return rgb, thermal, targets, past_rgb, past_thermal, indices
