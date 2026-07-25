"""Generic reproducibility and runtime utilities."""

import importlib.metadata
import os
import platform
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch; request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> str:
    """Resolve the portable 'auto' device setting."""
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def ensure_output_dir(output_dir: Path) -> Path:
    """Create and return an output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def runtime_versions() -> Dict[str, str]:
    """Capture the exact runtime used for a result bundle."""
    distributions = ["numpy", "pandas", "scikit-learn", "matplotlib", "torch", "torch-geometric"]
    versions = {name: importlib.metadata.version(name) for name in distributions}
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        **versions,
    }
