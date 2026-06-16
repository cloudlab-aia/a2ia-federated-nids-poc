"""Heterogeneous graph construction utilities."""

from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData


def standardize_matrix(x: np.ndarray) -> np.ndarray:
    """Estandariza la matriz numérica column-wise."""
    if x.shape[0] == 0:
        return x
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (x - mean) / std


def build_node_features(
    df: pd.DataFrame,
    nodes: List[str],
    node_col_1: str,
    node_col_2: str,
    feature_cols: List[str],
    extra_value_by_node: Dict[str, float],
) -> torch.Tensor:
    """Build node features from the average flow features attached to each node."""
    node_to_id = {node: idx for idx, node in enumerate(nodes)}
    feature_dim = len(feature_cols)
    sums = np.zeros((len(nodes), feature_dim), dtype=np.float32)
    counts = np.zeros((len(nodes), 1), dtype=np.float32)
    values = df[feature_cols].values.astype(np.float32)

    for side_col in [node_col_1, node_col_2]:
        ids = df[side_col].map(node_to_id).values
        for row_idx, node_idx in enumerate(ids):
            sums[node_idx] += values[row_idx]
            counts[node_idx, 0] += 1.0

    means = sums / np.maximum(counts, 1.0)
    log_counts = np.log1p(counts)
    extra = np.array([[extra_value_by_node.get(node, 0.0)] for node in nodes], dtype=np.float32)
    x = np.concatenate([means, log_counts, extra], axis=1)
    x = standardize_matrix(x)
    return torch.tensor(x, dtype=torch.float32)


def build_edge_features(df: pd.DataFrame, feature_cols: List[str]) -> torch.Tensor:
    """Build edge attributes from numeric flow features and protocol."""
    edge_attr = df[feature_cols + ["protocol"]].values.astype(np.float32)
    edge_attr = standardize_matrix(edge_attr)
    return torch.tensor(edge_attr, dtype=torch.float32)


def build_hetero_graph(df: pd.DataFrame, feature_cols: List[str]) -> HeteroData:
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
    y = torch.tensor(df["y"].values.astype(np.float32), dtype=torch.float32)

    ip_extra = {ip: 0.0 for ip in ip_nodes}
    port_extra = {}
    for port in port_nodes:
        try:
            port_extra[port] = float(port) / 65535.0
        except ValueError:
            port_extra[port] = 0.0

    data = HeteroData()
    data["ip"].x = build_node_features(df, ip_nodes, "src_ip", "dst_ip", feature_cols, ip_extra)
    data["port"].x = build_node_features(df, port_nodes, "src_port", "dst_port", feature_cols, port_extra)
    data["ip", "connects_to", "port"].edge_index = edge_index
    data["ip", "connects_to", "port"].edge_label_index = edge_index.clone()
    data["ip", "connects_to", "port"].edge_label = y
    data["ip", "connects_to", "port"].edge_attr = build_edge_features(df, feature_cols)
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
