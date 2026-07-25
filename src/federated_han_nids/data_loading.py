"""CICIDS2017 loading, cleaning, disjoint partitioning and normalization."""

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import COLUMN_ALIASES, PREFERRED_FLOW_FEATURES


@dataclass(frozen=True)
class TrainingStandardizer:
    """Z-score parameters fitted exclusively on pooled training rows."""

    columns: Tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray

    def transform(self, frame: pd.DataFrame, columns: Sequence[str] | None = None) -> np.ndarray:
        """Transform a requested subset using the stored training statistics."""
        selected = tuple(columns) if columns is not None else self.columns
        positions = [self.columns.index(column) for column in selected]
        values = frame.loc[:, list(selected)].to_numpy(dtype=np.float32)
        return (values - self.mean[positions]) / self.std[positions]

    def to_frame(self, seed: int) -> pd.DataFrame:
        """Return the fitted parameters in a persistence-friendly table."""
        return pd.DataFrame({
            "Seed": seed,
            "Feature": list(self.columns),
            "Training mean": self.mean,
            "Training std": self.std,
        })


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Remove BOM markers and surrounding spaces from column names."""
    df = df.copy()
    df.columns = df.columns.str.replace("\ufeff", "", regex=False).str.strip()
    return df


def find_column(df: pd.DataFrame, logical_name: str) -> str:
    """Find a dataset column using a logical name and defined aliases."""
    existing = set(df.columns)
    for alias in COLUMN_ALIASES[logical_name]:
        alias = alias.strip()
        if alias in existing:
            return alias
    raise ValueError(f"Required column '{logical_name}' was not found. Available columns: {list(df.columns)}")


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename heterogeneous column names to canonical internal names."""
    df = clean_column_names(df)
    mapping = {
        find_column(df, "src_ip"): "src_ip",
        find_column(df, "dst_ip"): "dst_ip",
        find_column(df, "src_port"): "src_port",
        find_column(df, "dst_port"): "dst_port",
        find_column(df, "protocol"): "protocol",
        find_column(df, "label"): "label",
    }
    return df.rename(columns=mapping)


def get_available_flow_features(df: pd.DataFrame) -> List[str]:
    """Return preferred numeric flow features present in a dataframe."""
    available = [col for col in PREFERRED_FLOW_FEATURES if col in df.columns]
    if not available:
        raise ValueError("No numeric flow features were found in the input dataframe.")
    return available


def load_and_clean_cicids(path: str) -> pd.DataFrame:
    """Load a CICIDS2017 CSV and retain stable source-row identifiers."""
    print(f"Loading {path}")
    df = pd.read_csv(path, low_memory=False)
    df = canonicalize_columns(df)
    df["source_row_id"] = np.arange(len(df), dtype=np.int64)
    feature_cols = get_available_flow_features(df)
    keep_cols = [
        "source_row_id", "src_ip", "dst_ip", "src_port", "dst_port",
        "protocol", "label", *feature_cols,
    ]
    df = df[keep_cols].copy()

    df["src_ip"] = df["src_ip"].astype(str)
    df["dst_ip"] = df["dst_ip"].astype(str)
    df["src_port"] = pd.to_numeric(df["src_port"], errors="coerce")
    df["dst_port"] = pd.to_numeric(df["dst_port"], errors="coerce")
    df["protocol"] = pd.to_numeric(df["protocol"], errors="coerce")

    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["y"] = np.where(df["label"].astype(str).str.upper().str.contains("BENIGN"), 0, 1)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    df["src_port"] = df["src_port"].astype(int).astype(str)
    df["dst_port"] = df["dst_port"].astype(int).astype(str)
    df["protocol"] = df["protocol"].astype(int)

    # Reduce the leverage of heavy-tailed features before fitting the training
    # z-score.  This deterministic transform does not use test statistics.
    for col in feature_cols:
        values = df[col].to_numpy(dtype=np.float64)
        df[col] = np.sign(values) * np.log1p(np.abs(values))

    return df


def _require_rows(frame: pd.DataFrame, required: int, name: str) -> None:
    if len(frame) < required:
        raise ValueError(f"{name} requires {required} rows, but only {len(frame)} are available after cleaning.")


def audit_disjoint_partitions(partitions: Dict[str, pd.DataFrame], seed: int) -> pd.DataFrame:
    """Verify that every source row occurs in exactly one partition."""
    rows = []
    for name, frame in partitions.items():
        duplicate_count = int(frame["source_row_id"].duplicated().sum())
        if duplicate_count:
            raise AssertionError(f"Partition {name} contains {duplicate_count} duplicated source rows.")

    for (name_a, frame_a), (name_b, frame_b) in combinations(partitions.items(), 2):
        overlap = set(frame_a["source_row_id"]).intersection(frame_b["source_row_id"])
        rows.append({"Seed": seed, "Partition A": name_a, "Partition B": name_b, "Overlap rows": len(overlap)})
        if overlap:
            raise AssertionError(f"Partitions {name_a} and {name_b} overlap in {len(overlap)} source rows.")
    return pd.DataFrame(rows)


def build_disjoint_partitions(
    friday: pd.DataFrame,
    seed: int,
    n_test_benign: int,
    n_test_attack: int,
    n_client_benign: int,
    n_client3_attack: int,
    max_benign_total: int,
    max_attack_total: int,
) -> tuple[list[pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Create three disjoint client partitions and a disjoint global test set."""
    benign = friday[friday["y"] == 0].copy()
    attacks = friday[friday["y"] == 1].copy()
    required_benign = n_test_benign + 3 * n_client_benign
    required_attack = n_test_attack + n_client3_attack

    _require_rows(benign, required_benign, "Benign split")
    _require_rows(attacks, required_attack, "Attack split")
    if max_benign_total < required_benign or max_attack_total < required_attack:
        raise ValueError("Configured sampling limits are smaller than the requested disjoint partitions.")

    benign_n = min(max_benign_total, len(benign))
    attack_n = min(max_attack_total, len(attacks))
    benign = benign.sample(n=benign_n, random_state=seed).sample(frac=1.0, random_state=seed + 1)
    attacks = attacks.sample(n=attack_n, random_state=seed + 2).sample(frac=1.0, random_state=seed + 3)

    cursor = 0
    test_benign = benign.iloc[cursor:cursor + n_test_benign].copy()
    cursor += n_test_benign
    client_benign = []
    for _ in range(3):
        client_benign.append(benign.iloc[cursor:cursor + n_client_benign].copy())
        cursor += n_client_benign

    test_attack = attacks.iloc[:n_test_attack].copy()
    client3_attack = attacks.iloc[n_test_attack:n_test_attack + n_client3_attack].copy()

    client1 = client_benign[0].sample(frac=1.0, random_state=seed + 11)
    client2 = client_benign[1].sample(frac=1.0, random_state=seed + 12)
    client3 = pd.concat([client_benign[2], client3_attack]).sample(frac=1.0, random_state=seed + 13)
    test = pd.concat([test_benign, test_attack]).sample(frac=1.0, random_state=seed + 14)

    partitions = {"Client 1": client1, "Client 2": client2, "Client 3": client3, "Global test": test}
    audit = audit_disjoint_partitions(partitions, seed)
    return [client1, client2, client3], test, audit


def fit_training_standardizer(training_frames: Sequence[pd.DataFrame], feature_cols: Sequence[str]) -> TrainingStandardizer:
    """Aggregate client sufficient statistics into a training-only z-score.

    The simulator has access to the client frames, but combines only count,
    mean and centred sum of squares.  No test row participates.  A deployed
    system would still need to protect these summaries in transit.
    """
    if not training_frames:
        raise ValueError("At least one training frame is required to fit normalization.")
    columns = tuple(feature_cols) + ("protocol",)
    total_count = 0
    mean = np.zeros(len(columns), dtype=np.float64)
    m2 = np.zeros(len(columns), dtype=np.float64)
    for frame in training_frames:
        values = frame.loc[:, list(columns)].to_numpy(dtype=np.float64)
        if len(values) == 0:
            raise ValueError("Training frames used for normalization must not be empty.")
        local_count = len(values)
        local_mean = values.mean(axis=0)
        local_m2 = np.sum((values - local_mean) ** 2, axis=0)
        combined_count = total_count + local_count
        delta = local_mean - mean
        mean = mean + delta * local_count / combined_count
        m2 = m2 + local_m2 + delta ** 2 * total_count * local_count / combined_count
        total_count = combined_count

    std = np.sqrt(m2 / total_count)
    std[std == 0.0] = 1.0
    return TrainingStandardizer(columns=columns, mean=mean.astype(np.float32), std=std.astype(np.float32))
