import unittest
import torch
from models.temporal.sampling import RecoverabilitySampler, compose_routes, sample_coordinates
from models.temporal.auxiliary import (
    feature_ground_truth,
    warp_reference,
    selection_labels,
    size_normalizers,
    auxiliary_losses,
    reference_masks,
)


class RecoverabilityTests(unittest.TestCase):
    def test_route_composition_is_in_destination_coordinates(self):
        swap = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
        identity = torch.eye(2)[None]
        self.assertTrue(torch.equal(compose_routes(swap, identity, swap), identity))

    def test_known_transform_and_padding(self):
        image = torch.arange(35.0).reshape(1, 1, 5, 7)
        affine = torch.tensor([[1.0, 2.0, 0.0]])  # forward ref_x=current_x+2
        ref = warp_reference(image, affine)
        self.assertTrue(torch.allclose(ref[..., 2:], image[..., :-2], atol=1e-5))
        truth, valid = feature_ground_truth((5, 7), (5, 7), affine)
        self.assertTrue(torch.allclose(truth[0, 0], torch.tensor([2.0, 0.0])))
        self.assertEqual(int(valid.sum()), 25)
        scale = torch.tensor([[0.5, 0.0, 0.0]])  # isotropic scale about image center
        truth, _ = feature_ground_truth((5, 7), (5, 7), scale)
        self.assertTrue(torch.allclose(truth[0, 0], torch.tensor([1.5, 1.0])))

    def test_labels_use_actual_errors_and_known_availability(self):
        # Correct noisy-direct remains D; wrong D/correct A -> A; both wrong -> null.
        direct = torch.tensor([[0.1, 1.0, 2.0, 0.1]], requires_grad=True)
        alternate = torch.tensor([[0.2, 0.1, 1.0, 0.1]], requires_grad=True)
        available = torch.tensor([[True, True, True, False]])
        labels = selection_labels(direct, alternate, available, threshold=0.5)
        self.assertEqual(labels.tolist(), [[0, 1, 2, 2]])
        self.assertFalse(labels.requires_grad)

    def test_object_scale_normalization_has_stride_floor(self):
        target = {
            "boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.01, 0.01, 0.001, 0.001]])
        }
        norm = size_normalizers([target], (4, 8), (32, 64), True)
        self.assertAlmostEqual(float(norm[0, 2 * 8 + 4]), (32 * 16) ** 0.5, places=4)
        self.assertEqual(float(norm.min()), 8.0)
        rgb = size_normalizers([target], (4, 8), (32, 64), False)
        self.assertTrue(torch.equal(rgb, torch.full_like(rgb, 8.0)))

    def test_overlapping_tiny_and_large_box_normalization_is_order_independent(self):
        boxes = torch.tensor([[0.5, 0.5, 0.001, 0.001], [0.5, 0.5, 0.8, 0.8]])
        tiny_first = size_normalizers([{"boxes": boxes}], (4, 8), (32, 64), True)
        large_first = size_normalizers(
            [{"boxes": boxes.flip(0)}], (4, 8), (32, 64), True
        )
        self.assertTrue(torch.equal(tiny_first, large_first))
        self.assertEqual(float(tiny_first[0, 2 * 8 + 4]), 8.0)

    def test_affine_padding_is_unavailable_to_both_readers(self):
        features = [torch.ones(1, 2, 2, 4)] * 2
        mask = reference_masks(
            features, False, torch.tensor([[1.0, 8.0, 0.0]]), (16, 32)
        )[0]
        self.assertTrue(torch.equal(mask[0, 0, :, 0], torch.zeros(2)))
        self.assertTrue(torch.equal(mask[0, 0, :, 1:], torch.ones(2, 3)))

    def test_multiscale_center_mapping_and_sampling(self):
        truth, valid = feature_ground_truth(
            (2, 4), (16, 32), torch.tensor([[1.0, 8.0, 0.0]])
        )
        self.assertTrue(torch.equal(truth[0, 0], torch.tensor([1.0, 0.0])))
        self.assertEqual(int(valid.sum()), 6)
        values = torch.arange(8.0).reshape(1, 1, 2, 4)
        coordinates = torch.tensor([[[0.0, 0.0], [3.0, 1.0], [1.5, 0.5]]])
        self.assertTrue(
            torch.allclose(
                sample_coordinates(values, coordinates).flatten(),
                torch.tensor([0.0, 7.0, 3.5]),
            )
        )

    def test_two_routes_read_same_past_values_and_null_identity(self):
        m = RecoverabilitySampler(
            channels=4, match_dim=4, key_grid=(3, 4), selector_width=8
        )
        now = torch.randn(1, 4, 6, 8)
        past = torch.randn_like(now)
        _, _, debug = m(now, now, past, past * 99, return_debug=True)
        for route, key in [
            ("direct", "direct_values"),
            ("alternate", "alternate_values"),
        ]:
            expected = sample_coordinates(past, debug[0][route + "_coordinates"])
            self.assertTrue(torch.allclose(debug[0][key], expected))
        for head in m.selectors:
            torch.nn.init.zeros_(head[-1].weight)
            head[-1].bias.data.copy_(torch.tensor([-1000.0, -1000.0, 1000.0]))
        rgb, thermal, debug = m(now, now, past, past * 99, return_debug=True)
        self.assertTrue(torch.equal(rgb, now))
        self.assertTrue(torch.equal(thermal, now))
        self.assertTrue(torch.equal(debug[0]["gates"].sum(-1), torch.ones(1, 48)))

    def test_independent_correspondence_and_detached_selection_gradients(self):
        torch.manual_seed(4)
        m = RecoverabilitySampler(
            channels=8, match_dim=4, key_grid=(3, 4), selector_width=8
        )
        for head in m.selectors:
            head[-1].bias.data.copy_(torch.tensor([-50.0, -50.0, 50.0]))
        x = [torch.randn(1, 8, 6, 8) for _ in range(4)]
        affine = torch.tensor([[1.0, 0.0, 0.0]])
        _, _, debug = m(*x, return_debug=True, detach_selector=True)
        corr, select, metrics = auxiliary_losses(
            debug,
            affine,
            [{"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])}],
            (48, 64),
            [torch.ones(1, 1, 6, 8)] * 2,
            threshold=0.5,
        )
        params = list(m.named_parameters())
        grad = torch.autograd.grad(
            select, [p for _, p in params], allow_unused=True, retain_graph=True
        )
        self.assertTrue(
            all(
                g is None
                for (n, _), g in zip(params, grad)
                if not n.startswith("selectors")
            )
        )
        self.assertGreater(
            sum(
                float(g.abs().sum())
                for (n, _), g in zip(params, grad)
                if n.startswith("selectors") and g is not None
            ),
            0,
        )
        grad = torch.autograd.grad(corr, [p for _, p in params], allow_unused=True)
        for prefix in ["direct_projection", "cross_projection"]:
            self.assertGreater(
                sum(
                    float(g.abs().sum())
                    for (n, _), g in zip(params, grad)
                    if n.startswith(prefix) and g is not None
                ),
                0,
            )
        self.assertTrue(torch.isfinite(corr + select))
        self.assertEqual(sum(metrics["label_counts"]), 96)


if __name__ == "__main__":
    unittest.main()
