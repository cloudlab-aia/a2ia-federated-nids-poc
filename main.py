#!/usr/bin/env python3
"""Command-line entry point for the revised proof of concept."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from federated_han_nids.config import (
    A2IA_LAMBDA_VALUES,
    FRIDAY_CSV,
    LOCAL_EPOCHS,
    OUTPUT_DIR,
    SEEDS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the revised A2IA federated HAN PoC.")
    parser.add_argument("--friday-csv", type=Path, default=FRIDAY_CSV, help="Path to the CICIDS2017 Friday DDoS CSV.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for per-seed and aggregate results.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="Complete experiment seeds.")
    parser.add_argument("--epochs", type=int, default=LOCAL_EPOCHS, help="Local full-graph training epochs.")
    parser.add_argument(
        "--lambda-values",
        type=float,
        nargs="+",
        default=list(A2IA_LAMBDA_VALUES),
        help=(
            "Non-negative A2IA amplification values for the sensitivity analysis. "
            "The primary value 12 must be included."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Delay the training-stack import so that ``python main.py --help`` remains
    # available before the optional scientific dependencies are installed.
    from federated_han_nids.experiment import run_experiment

    run_experiment(
        output_dir=args.output_dir,
        friday_csv=args.friday_csv,
        seeds=args.seeds,
        local_epochs=args.epochs,
        lambda_values=args.lambda_values,
    )
