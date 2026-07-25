"""Tests for FedAvg and the label-free A2IA weighting rule."""

import unittest

import numpy as np

try:
    import torch
except ImportError:  # The data-only checks remain runnable without PyTorch.
    torch = None

if torch is not None:
    from federated_han_nids.aggregation import (
        a2ia_aggregate,
        closest_update_pair,
        compute_a2ia_diagnostics,
        fedavg_aggregate,
    )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AggregationTests(unittest.TestCase):
    def make_model(self, value: float):
        model = torch.nn.Module()
        model.classifier = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.classifier.weight.fill_(value)
        return model

    def test_closest_pair_is_selected_without_labels(self) -> None:
        deltas = [
            {"classifier.weight": torch.tensor([0.0])},
            {"classifier.weight": torch.tensor([0.1])},
            {"classifier.weight": torch.tensor([5.0])},
        ]
        pair, distances = closest_update_pair(deltas)
        self.assertEqual(pair, (0, 1))
        self.assertLess(distances[(0, 1)], distances[(1, 2)])

    def test_a2ia_lambda_zero_is_exactly_fedavg(self) -> None:
        locals_ = [self.make_model(1.0), self.make_model(1.1), self.make_model(5.0)]
        counts = [12, 12, 14]

        fedavg_model, fedavg_weights = fedavg_aggregate(self.make_model(0.0), locals_, counts)
        a2ia_model, a2ia_weights, *_ = a2ia_aggregate(
            self.make_model(0.0), locals_, counts, lambda_amp=0.0, score_mode="classifier",
        )

        self.assertTrue(np.array_equal(a2ia_weights, fedavg_weights))
        self.assertTrue(torch.equal(a2ia_model.classifier.weight, fedavg_model.classifier.weight))

    def test_lambda_sweep_reuses_lambda_independent_diagnostics(self) -> None:
        base = self.make_model(0.0)
        locals_ = [self.make_model(1.0), self.make_model(1.1), self.make_model(5.0)]
        counts = [12, 12, 14]
        diagnostics = compute_a2ia_diagnostics(base, locals_, counts, score_mode="classifier")

        _, weights_3, scores_3, norms_3, pair_3, distances_3 = a2ia_aggregate(
            self.make_model(0.0),
            locals_,
            counts,
            lambda_amp=3.0,
            score_mode="classifier",
            diagnostics=diagnostics,
            verbose=False,
        )
        _, weights_24, scores_24, norms_24, pair_24, distances_24 = a2ia_aggregate(
            self.make_model(0.0),
            locals_,
            counts,
            lambda_amp=24.0,
            score_mode="classifier",
            diagnostics=diagnostics,
            verbose=False,
        )

        self.assertTrue(np.array_equal(scores_3, scores_24))
        self.assertTrue(np.array_equal(norms_3, norms_24))
        self.assertEqual(pair_3, pair_24)
        self.assertEqual(distances_3, distances_24)
        self.assertGreater(weights_24[2], weights_3[2])


if __name__ == "__main__":
    unittest.main()
