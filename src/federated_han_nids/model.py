"""HAN-based edge classifier model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HANConv


class HANFlowClassifier(nn.Module):
    """Classify network flows using source-IP, destination-port and edge attributes."""

    def __init__(
        self,
        metadata,
        edge_attr_dim: int,
        hidden_channels: int = 32,
        out_channels: int = 32,
        heads: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.han1 = HANConv(
            in_channels=-1,
            out_channels=hidden_channels,
            metadata=metadata,
            heads=heads,
            dropout=dropout,
        )
        self.han2 = HANConv(
            in_channels=hidden_channels,
            out_channels=out_channels,
            metadata=metadata,
            heads=heads,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(out_channels * 2 + edge_attr_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, data: HeteroData) -> torch.Tensor:
        """Return one logit per flow edge."""
        x_dict = self.han1(data.x_dict, data.edge_index_dict)
        x_dict = {node_type: F.relu(x) for node_type, x in x_dict.items()}
        x_dict = self.han2(x_dict, data.edge_index_dict)

        edge_label_index = data["ip", "connects_to", "port"].edge_label_index
        src = edge_label_index[0]
        dst = edge_label_index[1]
        ip_emb = x_dict["ip"][src]
        port_emb = x_dict["port"][dst]
        edge_attr = data["ip", "connects_to", "port"].edge_attr
        edge_emb = torch.cat([ip_emb, port_emb, edge_attr], dim=1)
        return self.classifier(edge_emb).view(-1)


def initialize_lazy_model(model: nn.Module, data: HeteroData, device: str) -> None:
    """Run one forward pass to initialize PyTorch Geometric lazy layers."""
    model.to(device)
    data = data.to(device)
    model.eval()
    with torch.no_grad():
        _ = model(data)
