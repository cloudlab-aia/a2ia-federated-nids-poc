"""Federated aggregation algorithms."""

import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import A2IA_LAMBDA, A2IA_SCORE_MODE


def get_model_delta(global_model: nn.Module, local_model: nn.Module) -> Dict[str, torch.Tensor]:
    """Return the difference between local and global trainable floating-point tensors."""
    global_state = global_model.state_dict()
    local_state = local_model.state_dict()
    return {
        name: local_state[name].detach().cpu().float() - global_state[name].detach().cpu().float()
        for name in global_state
        if torch.is_floating_point(global_state[name])
    }


def filter_delta(delta: Dict[str, torch.Tensor], mode: str) -> Dict[str, torch.Tensor]:
    """Select the tensors used to score client updates."""
    if mode == "all":
        return delta
    if mode == "classifier":
        return {name: value for name, value in delta.items() if name.startswith("classifier.")}
    raise ValueError(f"Invalid A2IA score mode: {mode}")


def delta_norm(delta: Dict[str, torch.Tensor]) -> float:
    """Compute the L2 norm of a model delta dictionary."""
    return float(np.sqrt(sum(torch.sum(value ** 2).item() for value in delta.values())))


def delta_distance(delta_a: Dict[str, torch.Tensor], delta_b: Dict[str, torch.Tensor]) -> float:
    """Compute the L2 distance between two model delta dictionaries."""
    return float(np.sqrt(sum(torch.sum((delta_a[name] - delta_b[name]) ** 2).item() for name in delta_a)))


def mean_delta(deltas: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Compute the arithmetic mean of several model delta dictionaries."""
    return {name: torch.stack([delta[name] for delta in deltas], dim=0).mean(dim=0) for name in deltas[0].keys()}


def fedavg_aggregate(base_model: nn.Module, local_models: List[nn.Module], weights: np.ndarray | None = None) -> nn.Module:
    """Aggregate local models using standard weighted FedAvg."""
    if weights is None:
        weights = np.ones(len(local_models), dtype=np.float64) / len(local_models)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / weights.sum()

    base_state = base_model.state_dict()
    new_state = copy.deepcopy(base_state)

    for name in base_state:
        if torch.is_floating_point(base_state[name]):
            stacked = torch.stack([model.state_dict()[name].detach().cpu().float() for model in local_models], dim=0)
            w = torch.tensor(weights, dtype=stacked.dtype).view(-1, *([1] * (stacked.dim() - 1)))
            new_state[name] = torch.sum(stacked * w, dim=0)
        else:
            new_state[name] = base_state[name]

    base_model.load_state_dict(new_state)
    return base_model


def a2ia_aggregate(
    base_model: nn.Module,
    local_models: List[nn.Module],
    benign_client_indexes: List[int],
    lambda_amp: float = A2IA_LAMBDA,
    score_mode: str = A2IA_SCORE_MODE,
) -> Tuple[nn.Module, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate local models using the A2IA update-distance weighting strategy."""
    full_deltas = [get_model_delta(base_model, model) for model in local_models]
    deltas = [filter_delta(delta, score_mode) for delta in full_deltas]
    benign_center = mean_delta([deltas[i] for i in benign_client_indexes])

    raw_norms = np.array([delta_norm(delta) for delta in deltas], dtype=np.float64)
    scores = np.array([delta_distance(delta, benign_center) for delta in deltas], dtype=np.float64)

    if scores.max() <= 0:
        weights = np.ones(len(local_models), dtype=np.float64) / len(local_models)
    else:
        normalized = scores / scores.max()
        weights = 1.0 + lambda_amp * normalized
        weights = weights / weights.sum()

    print("\nHAN update norms:")
    for i, value in enumerate(raw_norms, start=1):
        print(f"Client {i}: {value:.6f}")

    print("\nA2IA scores = distance to benign centroid:")
    for i, value in enumerate(scores, start=1):
        print(f"Client {i}: {value:.6f}")

    print("\nA2IA aggregation weights:")
    for i, weight in enumerate(weights, start=1):
        print(f"Client {i}: {weight:.6f}")

    return fedavg_aggregate(base_model, local_models, weights=weights), weights, scores, raw_norms
