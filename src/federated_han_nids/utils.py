"""Generic utility functions."""

import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Make pseudo-random operations reproducible when possible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_output_dir(output_dir: Path) -> Path:
    """Create and return the output directory used by the experiment."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
