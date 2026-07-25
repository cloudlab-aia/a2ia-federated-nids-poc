"""Pure NumPy weighting rules shared by FedAvg and A2IA."""

from typing import Sequence

import numpy as np


def normalize_weights(weights: Sequence[float], expected_length: int) -> np.ndarray:
    """Validate and normalize non-negative aggregation weights."""
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (expected_length,):
        raise ValueError(f"Expected {expected_length} weights, received shape {values.shape}.")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or values.sum() <= 0.0:
        raise ValueError("Aggregation weights must be finite, non-negative and have a positive sum.")
    return values / values.sum()


def sample_proportional_weights(sample_counts: Sequence[int]) -> np.ndarray:
    """Return the standard FedAvg weights n_k / sum_j(n_j)."""
    return normalize_weights(sample_counts, len(sample_counts))


def a2ia_amplified_weights(
    sample_counts: Sequence[int],
    scores: Sequence[float],
    lambda_amp: float,
) -> np.ndarray:
    """Amplify sample-proportional FedAvg weights using normalized scores."""
    if lambda_amp < 0.0:
        raise ValueError("A2IA lambda must be non-negative.")
    base_weights = sample_proportional_weights(sample_counts)
    score_values = np.asarray(scores, dtype=np.float64)
    if score_values.shape != base_weights.shape:
        raise ValueError("A2IA scores and client sample counts must have the same length.")
    if not np.all(np.isfinite(score_values)) or np.any(score_values < 0.0):
        raise ValueError("A2IA scores must be finite and non-negative.")
    # Preserve bit-for-bit equivalence with the FedAvg weighting path.  This is
    # both a mathematical boundary condition and a consistency control in the
    # lambda sensitivity experiment.
    if lambda_amp == 0.0:
        return base_weights.copy()
    if score_values.max() <= np.finfo(np.float64).eps:
        normalized_scores = np.zeros_like(score_values)
    else:
        normalized_scores = score_values / score_values.max()
    return normalize_weights(
        base_weights * (1.0 + lambda_amp * normalized_scores),
        len(base_weights),
    )
