"""Model evaluation functions."""

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch_geometric.data import HeteroData

from .config import THRESHOLD
from .training import predict_proba


@np.errstate(divide="ignore", invalid="ignore")
def _noop() -> None:
    pass


def evaluate_model(
    name: str,
    model: nn.Module,
    data: HeteroData,
    threshold: float = THRESHOLD,
    device: str = "cpu",
) -> Dict[str, float]:
    probs = predict_proba(model, data, device=device)
    y_true = data["ip", "connects_to", "port"].edge_label.detach().cpu().numpy().astype(int)
    y_pred = (probs >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    attack_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    attack_precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    attack_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    false_negatives = int(cm[1, 0]) if cm.shape == (2, 2) else 0
    false_positives = int(cm[0, 1]) if cm.shape == (2, 2) else 0

    print("\n==============================")
    print(name)
    print("==============================")
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=["BENIGN", "ATTACK"], zero_division=0))
    print("Confusion matrix [BENIGN, ATTACK]:")
    print(cm)
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Attack precision:  {attack_precision:.4f}")
    print(f"Attack recall:     {attack_recall:.4f}")
    print(f"Attack F1:         {attack_f1:.4f}")
    print(f"False positives:   {false_positives}")
    print(f"False negatives:   {false_negatives}")

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Attack precision": attack_precision,
        "Attack recall": attack_recall,
        "Attack F1": attack_f1,
        "False positives": false_positives,
        "False negatives": false_negatives,
    }
