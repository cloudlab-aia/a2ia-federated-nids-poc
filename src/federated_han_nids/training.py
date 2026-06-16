"""Local training and inference utilities."""

import copy
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from .config import LEARNING_RATE, LOCAL_EPOCHS, WEIGHT_DECAY


def get_pos_weight(data: HeteroData, device: str) -> torch.Tensor:
    """Compute a positive-class weight for imbalanced binary classification."""
    y = data["ip", "connects_to", "port"].edge_label
    n_pos = float((y == 1).sum().item())
    n_neg = float((y == 0).sum().item())
    value = 1.0 if n_pos == 0 else max(1.0, n_neg / n_pos)
    return torch.tensor([value], dtype=torch.float32, device=device)


def train_local_model(
    global_model: nn.Module,
    data: HeteroData,
    epochs: int = LOCAL_EPOCHS,
    lr: float = LEARNING_RATE,
    device: str = "cpu",
) -> Tuple[nn.Module, List[float]]:
    """Train a local copy of the global model on a single client graph."""
    local_model = copy.deepcopy(global_model).to(device)
    data = data.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=get_pos_weight(data, device))
    optimizer = torch.optim.Adam(local_model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    y = data["ip", "connects_to", "port"].edge_label.to(device)
    losses = []

    local_model.train()
    for _ in range(1, epochs + 1):
        optimizer.zero_grad()
        logits = local_model(data)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return local_model, losses


@torch.no_grad()
def predict_proba(model: nn.Module, data: HeteroData, device: str = "cpu") -> np.ndarray:
    """Return attack probabilities for every flow edge."""
    model = model.to(device)
    data = data.to(device)
    model.eval()
    logits = model(data)
    return torch.sigmoid(logits).detach().cpu().numpy()
