"""Heterogeneous graph construction using training-fitted normalization."""

from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from .data_loading import TrainingStandardizer


def build_node_features(
    df: pd.DataFrame,
    nodes: List[str],
    node_col_1: str,
    node_col_2: str,
    feature_cols: List[str],
    extra_value_by_node: Dict[str, float],
    standardizer: TrainingStandardizer,
) -> torch.Tensor:
    """Build node features from training-standardized incident flow values."""
    node_to_id = {node: idx for idx, node in enumerate(nodes)}
    feature_dim = len(feature_cols)
    sums = np.zeros((len(nodes), feature_dim), dtype=np.float32)
    counts = np.zeros((len(nodes), 1), dtype=np.float32)
    values = standardizer.transform(df, feature_cols)

    for side_col in [node_col_1, node_col_2]:
        ids = df[side_col].map(node_to_id).to_numpy()
        np.add.at(sums, ids, values)
        np.add.at(counts[:, 0], ids, 1.0)

    means = sums / np.maximum(counts, 1.0)
    # These two structural features use fixed transforms rather than statistics
    # estimated separately from each graph.
    log_counts = np.log1p(counts)
    extra = np.array([[extra_value_by_node.get(node, 0.0)] for node in nodes], dtype=np.float32)
    x = np.concatenate([means, log_counts, extra], axis=1)
    return torch.tensor(x, dtype=torch.float32)


def build_edge_features(df: pd.DataFrame, feature_cols: List[str], standardizer: TrainingStandardizer) -> torch.Tensor:
    """Build edge attributes using the same training-fitted z-score."""
    edge_attr = standardizer.transform(df, [*feature_cols, "protocol"])
    return torch.tensor(edge_attr, dtype=torch.float32)


def build_hetero_graph(df: pd.DataFrame, feature_cols: List[str], standardizer: TrainingStandardizer) -> HeteroData:
    """Create an IP-port heterogeneous graph from CICIDS2017 flow rows."""
    df = df.copy().reset_index(drop=True)
    ip_nodes = pd.concat([df["src_ip"], df["dst_ip"]]).astype(str).unique().tolist()
    port_nodes = pd.concat([df["src_port"], df["dst_port"]]).astype(str).unique().tolist()

    ip_to_id = {ip: idx for idx, ip in enumerate(ip_nodes)}
    port_to_id = {port: idx for idx, port in enumerate(port_nodes)}

    src_ip_idx = torch.tensor([ip_to_id[ip] for ip in df["src_ip"].astype(str)], dtype=torch.long)
    dst_port_idx = torch.tensor([port_to_id[port] for port in df["dst_port"].astype(str)], dtype=torch.long)
    edge_index = torch.stack([src_ip_idx, dst_port_idx], dim=0)
    rev_edge_index = torch.stack([dst_port_idx, src_ip_idx], dim=0)
    y = torch.tensor(df["y"].to_numpy(dtype=np.float32), dtype=torch.float32)

    ip_extra = {ip: 0.0 for ip in ip_nodes}
    port_extra = {}
    for port in port_nodes:
        try:
            port_extra[port] = float(port) / 65535.0
        except ValueError:
            port_extra[port] = 0.0

    data = HeteroData()
    data["ip"].x = build_node_features(
        df, ip_nodes, "src_ip", "dst_ip", feature_cols, ip_extra, standardizer,
    )
    data["port"].x = build_node_features(
        df, port_nodes, "src_port", "dst_port", feature_cols, port_extra, standardizer,
    )
    data["ip", "connects_to", "port"].edge_index = edge_index
    data["ip", "connects_to", "port"].edge_label_index = edge_index.clone()
    data["ip", "connects_to", "port"].edge_label = y
    data["ip", "connects_to", "port"].edge_attr = build_edge_features(df, feature_cols, standardizer)
    data["port", "rev_connects_to", "ip"].edge_index = rev_edge_index
    return data


def describe_graph(name: str, data: HeteroData) -> Dict[str, int]:
    """Return a compact summary of the graph composition."""
    y = data["ip", "connects_to", "port"].edge_label.detach().cpu()
    return {
        "Graph": name,
        "IP nodes": int(data["ip"].num_nodes),
        "Port nodes": int(data["port"].num_nodes),
        "Benign flows": int((y == 0).sum().item()),
        "Attack flows": int((y == 1).sum().item()),
        "Flow edges": int(y.numel()),
    }
