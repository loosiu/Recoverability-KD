from copy import deepcopy
import unittest
from unittest.mock import patch
import torch
from engine.system import TrainingSystem, projected_features, detect_projected
from models.temporal.distillation import capture_detector
from models.detector import build_detector


def config():
    return dict(
        model=dict(
            num_classes=3,
            hidden_dim=32,
            num_queries=12,
            num_decoder_layers=2,
            num_denoising=4,
            pretrained=False,
            architecture="dual_rtdetr",
            use_dfca=False,
            use_sse=False,
            use_fref=False,
        ),
        loss=dict(mask_weight=0.0),
        temporal=dict(
            channels=32, match_dim=8, key_grid=(3, 4), levels=3, selector_width=8
        ),
        distillation=dict(teacher=1.0, tfd=1.0, cqd=5.0),
        auxiliary=dict(correspondence_weight=0.1, selection_weight=0.1, threshold=0.5),
        train=dict(
            lr=0.00025,
            weight_decay=0.0001,
            optimizer_groups="rtdetr",
            backbone_lr_multiplier=0.1,
        ),
    )


class SystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.system = TrainingSystem(config())

    def batch(self, history=True):
        rgb = torch.rand(2, 3, 64, 96)
        thermal = torch.rand_like(rgb)
        targets = [
            dict(boxes=torch.tensor([[0.5, 0.5, 0.04, 0.06]]), labels=torch.tensor([0]))
            for _ in range(2)
        ]
        return (
            rgb,
            thermal,
            targets,
            rgb[:1] if history else rgb[:0],
            thermal[:1] if history else thermal[:0],
            torch.tensor([1] if history else [], dtype=torch.long),
        )

    def test_student_and_trainable_teacher_match_original_baseline_initialization(self):
        options = config()
        torch.manual_seed(73)
        baseline = build_detector(options["model"])
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(73)
        system = TrainingSystem(options)
        for name, value in baseline.state_dict().items():
            self.assertTrue(torch.equal(value, system.student.state_dict()[name]), name)
            self.assertTrue(torch.equal(value, system.teacher.state_dict()[name]), name)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        self.assertEqual(
            [p.requires_grad for p in system.teacher.parameters()],
            [p.requires_grad for p in baseline.parameters()],
        )
        self.assertTrue(system.train().teacher.training)

    def test_trained_detector_checkpoints_are_rejected_in_joint_mode(self):
        options = config()
        options["teacher_checkpoint"] = "old_trained.pth"
        with self.assertRaises(ValueError):
            TrainingSystem(options)

    def test_projected_path_exactly_preserves_baseline(self):
        teacher = self.system.teacher.eval()
        r = torch.rand(1, 3, 64, 96)
        t = torch.rand_like(r)
        with torch.no_grad():
            standard = teacher(r, t)
            alternative = detect_projected(teacher, *projected_features(teacher, r, t))
        self.assertTrue(
            torch.equal(standard["pred_logits"], alternative["pred_logits"])
        )
        self.assertTrue(torch.equal(standard["pred_boxes"], alternative["pred_boxes"]))

    def test_no_history_trains_both_current_detectors_without_temporal_or_kd(self):
        model = self.system.train()
        model.zero_grad(set_to_none=True)
        with patch.object(
            model.temporal, "forward", side_effect=AssertionError("temporal called")
        ):
            with patch.object(
                model, "auxiliary", side_effect=AssertionError("auxiliary called")
            ):
                loss, metrics, parts = model.loss(
                    self.batch(False), return_components=True
                )
                loss.backward()
        self.assertEqual(metrics["history_count"], 0)
        self.assertEqual(metrics["teacher_count"], 2)
        self.assertEqual(metrics["tfd"], 0.0)
        self.assertEqual(metrics["cqd"], 0.0)
        self.assertGreater(float(parts["teacher_detection"]), 0.0)
        self.assertTrue(all(p.grad is None for p in model.temporal.parameters()))
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.teacher.parameters()
            )
        )

    def test_auxiliary_trains_only_reader_and_head_without_decoder_or_teacher_buffer_changes(
        self,
    ):
        model = self.system.train()
        batch = self.batch()
        with torch.no_grad():
            current = projected_features(model.teacher, batch[0][1:], batch[1][1:])
        before = {k: v.clone() for k, v in model.teacher.named_buffers()}
        with patch.object(
            model.teacher.decoder,
            "forward",
            side_effect=AssertionError("aux decoder called"),
        ):
            corr, select, metrics = model.auxiliary(
                batch[0][1:], batch[1][1:], [batch[2][1]]
            )
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        grads = torch.autograd.grad(
            corr + select, [p for _, p in params], allow_unused=True
        )
        self.assertTrue(
            all(
                g is None
                for (n, _), g in zip(params, grads)
                if n.startswith(("student", "teacher"))
            )
        )
        self.assertGreater(
            sum(
                float(g.abs().sum())
                for (n, _), g in zip(params, grads)
                if n.startswith("temporal") and g is not None
            ),
            0,
        )
        self.assertTrue(
            all(torch.equal(v, before[k]) for k, v in model.teacher.named_buffers())
        )
        self.assertTrue(model.teacher.training)
        self.assertGreater(sum(metrics["label_counts"]), 0)

    def test_detection_trains_teacher_and_reader_but_kd_trains_only_student(self):
        model = self.system.train()
        model.zero_grad(set_to_none=True)
        loss, metrics, parts = model.loss(self.batch(), return_components=True)
        self.assertEqual(metrics["teacher_count"], 2)
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        det = torch.autograd.grad(
            parts["teacher_detection"],
            [p for _, p in params],
            allow_unused=True,
            retain_graph=True,
        )
        for prefix in [
            "teacher.rgb_backbone",
            "teacher.thermal_backbone",
            "teacher.encoder",
            "teacher.decoder",
            "temporal",
        ]:
            self.assertGreater(
                sum(
                    float(g.abs().sum())
                    for (n, _), g in zip(params, det)
                    if n.startswith(prefix) and g is not None
                ),
                0,
                prefix,
            )
        self.assertTrue(
            all(g is None for (n, _), g in zip(params, det) if n.startswith("student"))
        )
        kd = torch.autograd.grad(
            parts["tfd"] + parts["cqd"],
            [p for _, p in params],
            allow_unused=True,
            retain_graph=True,
        )
        self.assertTrue(
            all(
                g is None
                for (n, _), g in zip(params, kd)
                if n.startswith(("teacher", "temporal"))
            )
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(model.teacher.training)
        for module in [model.student, model.teacher, model.temporal]:
            self.assertTrue(
                any(
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in module.parameters()
                )
            )

    def test_optimizer_covers_both_detectors_and_reader_once_with_matching_groups(self):
        model = self.system
        opt = model.optimizer()
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(
            set(ids), {id(p) for p in model.parameters() if p.requires_grad}
        )
        groups = {g["group_name"]: g for g in opt.param_groups}
        self.assertEqual(
            groups["teacher_backbone"]["lr_scale"], groups["backbone"]["lr_scale"]
        )
        self.assertEqual(groups["teacher_encoder_no_decay"]["weight_decay"], 0.0)

    def test_teacher_dn_queries_are_removed_consistently_from_cqd_cache(self):
        model = self.system.train()
        r, t, targets, *_ = self.batch()
        output, cache = capture_detector(
            model.teacher, lambda: model.teacher(r, t, targets)
        )
        self.assertGreater(output["dn_meta"]["dn_num_split"][0], 0)
        for key in ["initial", "reference", "decoded"]:
            self.assertEqual(cache[key].shape[1], 12, key)

    def test_student_gradient_clip_is_independent_of_teacher_magnitude(self):
        model = self.system
        model.zero_grad(set_to_none=True)
        sp = next(p for p in model.student.parameters() if p.requires_grad)
        tp = next(p for p in model.teacher.parameters() if p.requires_grad)
        sp.grad = torch.ones_like(sp)
        tp.grad = torch.full_like(tp, 1e6)
        model.clip_gradients(0.1)
        self.assertAlmostEqual(float(sp.grad.norm()), 0.1, places=5)
        self.assertAlmostEqual(float(tp.grad.norm()), 0.1, places=5)
        model.zero_grad(set_to_none=True)


if __name__ == "__main__":
    unittest.main()
