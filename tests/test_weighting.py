"""Tests for claims-critical pure weighting formulas."""

import unittest

import numpy as np

from federated_han_nids.weighting import a2ia_amplified_weights, sample_proportional_weights


class WeightingTests(unittest.TestCase):
    def test_fedavg_is_sample_proportional(self) -> None:
        weights = sample_proportional_weights([12000, 12000, 14000])
        self.assertTrue(np.allclose(weights, [12 / 38, 12 / 38, 14 / 38]))

    def test_a2ia_lambda_zero_is_exactly_fedavg(self) -> None:
        counts = [12000, 12000, 14000]
        scores = [0.1, 0.2, 2.0]
        self.assertTrue(np.array_equal(
            a2ia_amplified_weights(counts, scores, lambda_amp=0.0),
            sample_proportional_weights(counts),
        ))

    def test_larger_score_receives_amplification(self) -> None:
        weights = a2ia_amplified_weights([1, 1, 1], [0.0, 0.0, 1.0], lambda_amp=12.0)
        self.assertGreater(weights[2], weights[0])
        self.assertAlmostEqual(float(weights.sum()), 1.0)

    def test_highest_score_weight_grows_with_lambda(self) -> None:
        counts = [12000, 12000, 14000]
        scores = [0.05, 0.08, 1.0]
        client_3_weights = [
            a2ia_amplified_weights(counts, scores, lambda_amp=value)[2]
            for value in [0.0, 3.0, 6.0, 12.0, 24.0]
        ]
        self.assertTrue(all(
            right > left
            for left, right in zip(client_3_weights, client_3_weights[1:])
        ))


if __name__ == "__main__":
    unittest.main()
