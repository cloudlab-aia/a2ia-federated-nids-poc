"""FedAvg and A2IA aggregation for a controlled honest-client scenario."""

import copy
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import A2IA_LAMBDA, A2IA_SCORE_MODE
from .weighting import (
    a2ia_amplified_weights,
    normalize_weights,
    sample_proportional_weights,
)

Delta = Dict[str, torch.Tensor]
A2IADiagnostics = Tuple[
    np.ndarray,
    np.ndarray,
    Tuple[int, int],
    Dict[Tuple[int, int], float],
]


def get_model_delta(global_model: nn.Module, local_model: nn.Module) -> Delta:
    """Return local minus initial global floating-point state tensors."""
    global_state = global_model.state_dict()
    local_state = local_model.state_dict()
    return {
        name: local_state[name].detach().cpu().float() - global_state[name].detach().cpu().float()
        for name in global_state
        if torch.is_floating_point(global_state[name])
    }


def filter_delta(delta: Delta, mode: str) -> Delta:
    """Project an update onto the tensors used for A2IA scoring."""
    if mode == "all":
        selected = delta
    elif mode == "classifier":
        selected = {name: value for name, value in delta.items() if name.startswith("classifier.")}
    else:
        raise ValueError(f"Invalid A2IA score mode: {mode}")
    if not selected:
        raise ValueError(f"A2IA score projection '{mode}' selected no parameters.")
    return selected


def delta_norm(delta: Delta) -> float:
    """Compute the L2 norm of a model delta dictionary."""
    return float(np.sqrt(sum(torch.sum(value ** 2).item() for value in delta.values())))


def delta_distance(delta_a: Delta, delta_b: Delta) -> float:
    """Compute the L2 distance between two projected model updates."""
    if delta_a.keys() != delta_b.keys():
        raise ValueError("Model deltas do not contain the same tensors.")
    return float(np.sqrt(sum(torch.sum((delta_a[name] - delta_b[name]) ** 2).item() for name in delta_a)))


def weighted_mean_delta(deltas: Sequence[Delta], weights: Sequence[float]) -> Delta:
    """Compute an element-wise weighted mean of model deltas."""
    weights_array = normalize_weights(weights, len(deltas))
    return {
        name: sum(delta[name] * float(weight) for delta, weight in zip(deltas, weights_array))
        for name in deltas[0]
    }


def aggregate_models(base_model: nn.Module, local_models: List[nn.Module], weights: Sequence[float]) -> nn.Module:
    """Aggregate complete local model states with supplied normalized weights."""
    weights_array = normalize_weights(weights, len(local_models))
    base_state = base_model.state_dict()
    new_state = copy.deepcopy(base_state)

    for name in base_state:
        if torch.is_floating_point(base_state[name]):
            stacked = torch.stack([model.state_dict()[name].detach().cpu().float() for model in local_models], dim=0)
            tensor_weights = torch.tensor(weights_array, dtype=stacked.dtype).view(
                -1, *([1] * (stacked.dim() - 1)),
            )
            new_state[name] = torch.sum(stacked * tensor_weights, dim=0)
        else:
            new_state[name] = base_state[name]

    base_model.load_state_dict(new_state)
    return base_model


def fedavg_aggregate(
    base_model: nn.Module,
    local_models: List[nn.Module],
    sample_counts: Sequence[int],
) -> Tuple[nn.Module, np.ndarray]:
    """Aggregate with standard sample-proportional FedAvg."""
    weights = sample_proportional_weights(sample_counts)
    return aggregate_models(base_model, local_models, weights), weights


def closest_update_pair(deltas: Sequence[Delta]) -> Tuple[Tuple[int, int], Dict[Tuple[int, int], float]]:
    """Select the closest client-update pair without using client labels."""
    if len(deltas) < 3:
        raise ValueError("Majority-consensus selection requires at least three client updates.")
    distances = {(i, j): delta_distance(deltas[i], deltas[j]) for i, j in combinations(range(len(deltas)), 2)}
    # Python's stable tuple ordering makes ties deterministic.
    pair = min(distances, key=lambda item: (distances[item], item))
    return pair, distances


def compute_a2ia_diagnostics(
    base_model: nn.Module,
    local_models: List[nn.Module],
    sample_counts: Sequence[int],
    score_mode: str = A2IA_SCORE_MODE,
) -> A2IADiagnostics:
    """Compute the lambda-independent quantities used by A2IA.

    The projected updates, inferred reference and anomaly scores depend on the
    trained local models, but not on lambda.  Computing them once allows a fair
    sensitivity analysis in which only the amplification strength changes.
    """
    full_deltas = [get_model_delta(base_model, model) for model in local_models]
    deltas = [filter_delta(delta, score_mode) for delta in full_deltas]
    consensus_pair, pairwise_distances = closest_update_pair(deltas)

    pair_weights = [sample_counts[index] for index in consensus_pair]
    reference = weighted_mean_delta([deltas[index] for index in consensus_pair], pair_weights)
    raw_norms = np.array([delta_norm(delta) for delta in deltas], dtype=np.float64)
    scores = np.array([delta_distance(delta, reference) for delta in deltas], dtype=np.float64)
    return scores, raw_norms, consensus_pair, pairwise_distances


def a2ia_aggregate(
    base_model: nn.Module,
    local_models: List[nn.Module],
    sample_counts: Sequence[int],
    lambda_amp: float = A2IA_LAMBDA,
    score_mode: str = A2IA_SCORE_MODE,
    diagnostics: Optional[A2IADiagnostics] = None,
    verbose: bool = True,
) -> Tuple[nn.Module, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int], Dict[Tuple[int, int], float]]:
    """Amplify FedAvg weights by distance from an inferred majority reference.

    The reference is the sample-weighted centroid of the closest pair of
    projected client updates.  This removes oracle client labels, but it is not
    a Byzantine-robust rule: malicious or colluding clients are out of scope.

    ``diagnostics`` may be supplied when several lambda values are evaluated
    over the same local updates.  Lambda changes only the final weights.
    """
    if diagnostics is None:
        diagnostics = compute_a2ia_diagnostics(
            base_model,
            local_models,
            sample_counts,
            score_mode=score_mode,
        )
    scores, raw_norms, consensus_pair, pairwise_distances = diagnostics

    weights = a2ia_amplified_weights(sample_counts, scores, lambda_amp)

    if verbose:
        print("\nProjected update norms:")
        for i, value in enumerate(raw_norms, start=1):
            print(f"Client {i}: {value:.6f}")
        print(f"\nClosest-pair majority reference: clients {consensus_pair[0] + 1} and {consensus_pair[1] + 1}")
        print("A2IA scores = distance to majority-consensus reference:")
        for i, value in enumerate(scores, start=1):
            print(f"Client {i}: {value:.6f}")
        print(f"\nA2IA aggregation weights (lambda={lambda_amp:g}):")
        for i, weight in enumerate(weights, start=1):
            print(f"Client {i}: {weight:.6f}")

    model = aggregate_models(base_model, local_models, weights)
    return model, weights, scores, raw_norms, consensus_pair, pairwise_distances
