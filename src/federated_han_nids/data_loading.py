"""Dataset loading, column normalization, and cleaning and sampling utilities."""

import warnings
from typing import List

import numpy as np
import pandas as pd

from .config import COLUMN_ALIASES, PREFERRED_FLOW_FEATURES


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
    """Return the preferred numeric flow features that are present in a dataframe."""
    available = [col for col in PREFERRED_FLOW_FEATURES if col in df.columns]
    if not available:
        raise ValueError("No numeric flow features were found in the input dataframe.")
    return available


def load_and_clean_cicids(path: str) -> pd.DataFrame:
    """Load a CICIDS2017 CSV file and return a cleaned dataframe ready for graph creation."""
    print(f"Loading {path}")
    df = pd.read_csv(path, low_memory=False)
    df = canonicalize_columns(df)
    feature_cols = get_available_flow_features(df)
    keep_cols = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "label"] + feature_cols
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

    # Log-scale heavy-tailed numeric flow features while preserving sign.
    for col in feature_cols:
        values = df[col].astype(float).values
        df[col] = np.sign(values) * np.log1p(np.abs(values))

    return df


def safe_sample(df: pd.DataFrame, n: int, random_state: int, name: str) -> pd.DataFrame:
    """Recoge n filas, o todas si el dataframe es menor de lo requerido"""
    if len(df) == 0:
        raise ValueError(f"No rows are available for {name}.")
    if n > len(df):
        warnings.warn(f"Requested {n} rows for {name}, but only {len(df)} are available. All rows will be used.")
        n = len(df)
    return df.sample(n=n, random_state=random_state)
