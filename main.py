#!/usr/bin/env python3
"""Main entry point for the proof of concept."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from federated_han_nids.experiment import run_experiment


if __name__ == "__main__":
    run_experiment()
