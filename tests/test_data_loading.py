"""Tests for the claims-critical partition and normalization logic."""

import unittest

import numpy as np
import pandas as pd

from federated_han_nids.data_loading import (
    build_disjoint_partitions,
    fit_training_standardizer,
)


def synthetic_friday() -> pd.DataFrame:
    size = 50
    return pd.DataFrame({
        "source_row_id": np.arange(size),
        "y": [0] * 36 + [1] * 14,
        "feature": np.arange(size, dtype=float),
        "protocol": [6] * size,
    })


def split(frame: pd.DataFrame, seed: int):
    return build_disjoint_partitions(
        frame,
        seed=seed,
        n_test_benign=3,
        n_test_attack=2,
        n_client_benign=4,
        n_client3_attack=2,
        max_benign_total=30,
        max_attack_total=10,
    )


class DataLoadingTests(unittest.TestCase):
    def test_partitions_have_exact_sizes_classes_and_zero_overlap(self) -> None:
        clients, test, audit = split(synthetic_friday(), seed=42)

        self.assertEqual([len(client) for client in clients], [4, 4, 6])
        self.assertEqual(len(test), 5)
        self.assertEqual(clients[0]["y"].value_counts().to_dict(), {0: 4})
        self.assertEqual(clients[1]["y"].value_counts().to_dict(), {0: 4})
        self.assertEqual(clients[2]["y"].value_counts().to_dict(), {0: 4, 1: 2})
        self.assertEqual(test["y"].value_counts().to_dict(), {0: 3, 1: 2})
        self.assertTrue((audit["Overlap rows"] == 0).all())

    def test_partitioning_is_reproducible_for_a_seed(self) -> None:
        first_clients, first_test, _ = split(synthetic_friday(), seed=43)
        second_clients, second_test, _ = split(synthetic_friday(), seed=43)

        for first, second in zip(first_clients, second_clients):
            self.assertEqual(first["source_row_id"].tolist(), second["source_row_id"].tolist())
        self.assertEqual(first_test["source_row_id"].tolist(), second_test["source_row_id"].tolist())

    def test_standardizer_uses_only_supplied_training_rows(self) -> None:
        train_a = pd.DataFrame({"feature": [0.0, 2.0], "protocol": [6.0, 6.0]})
        train_b = pd.DataFrame({"feature": [4.0, 6.0], "protocol": [6.0, 6.0]})
        held_out = pd.DataFrame({"feature": [1000.0], "protocol": [17.0]})

        scaler = fit_training_standardizer([train_a, train_b], ["feature"])
        transformed = scaler.transform(held_out, ["feature", "protocol"])

        self.assertTrue(np.isclose(scaler.mean[0], 3.0))
        self.assertTrue(np.isclose(scaler.std[0], np.sqrt(5.0)))
        self.assertEqual(scaler.mean[1], 6.0)
        self.assertEqual(scaler.std[1], 1.0)
        self.assertGreater(transformed[0, 0], 400.0)


if __name__ == "__main__":
    unittest.main()
