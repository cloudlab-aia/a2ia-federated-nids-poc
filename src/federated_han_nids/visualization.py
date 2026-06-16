"""Result persistence and plotting functions."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_results_tables(out_dir: Path, graph_summary: pd.DataFrame, results_df: pd.DataFrame, weights_df: pd.DataFrame, losses_df: pd.DataFrame) -> None:
    """Write experiment tables to CSV files."""
    graph_summary.to_csv(out_dir / "graph_summary.csv", index=False)
    results_df.to_csv(out_dir / "results_summary.csv", index=False)
    weights_df.to_csv(out_dir / "aggregation_weights.csv", index=False)
    losses_df.to_csv(out_dir / "training_losses.csv", index=False)


def plot_recall(results_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot attack recall for every evaluated model."""
    plt.figure(figsize=(9, 5))
    plt.bar(results_df["Model"], results_df["Attack recall"])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Attack recall")
    plt.ylim(0, 1.05)
    plt.title("Attack recall comparison")
    plt.tight_layout()
    plt.savefig(out_dir / "attack_recall_han.png", dpi=300)
    plt.close()


def plot_false_negatives(results_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot false negatives for every evaluated model."""
    plt.figure(figsize=(9, 5))
    plt.bar(results_df["Model"], results_df["False negatives"])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("False negatives")
    plt.title("False negatives by model")
    plt.tight_layout()
    plt.savefig(out_dir / "false_negatives_han.png", dpi=300)
    plt.close()


def plot_weights(weights_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot FedAvg and A2IA aggregation weights."""
    plot_df = weights_df[["Client", "FedAvg weight", "A2IA weight"]].rename(columns={"FedAvg weight": "FedAvg", "A2IA weight": "A2IA"})
    ax = plot_df.plot(x="Client", kind="bar", figsize=(8, 5))
    ax.set_ylabel("Aggregation weight")
    ax.set_title("FedAvg vs A2IA aggregation weights")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "aggregation_weights_han.png", dpi=300)
    plt.close()


def plot_scores(weights_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot the A2IA score assigned to each client."""
    plt.figure(figsize=(8, 5))
    plt.bar(weights_df["Client"], weights_df["A2IA score"])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Distance to benign centroid")
    plt.title("A2IA score by client")
    plt.tight_layout()
    plt.savefig(out_dir / "a2ia_scores_han.png", dpi=300)
    plt.close()


def plot_losses(losses_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot local training loss curves."""
    plt.figure(figsize=(8, 5))
    for client in losses_df["Client"].unique():
        sub = losses_df[losses_df["Client"] == client]
        plt.plot(sub["Epoch"], sub["Loss"], label=client)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Local HAN training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "losses_han.png", dpi=300)
    plt.close()


def print_final_summary(out_dir: Path, graph_summary: pd.DataFrame, results_df: pd.DataFrame, weights_df: pd.DataFrame) -> None:
    """Print a compact final experiment summary."""
    print("\n\n============================================================")
    print("FINAL SUMMARY: FEDERATED HAN POC")
    print("============================================================")
    print("\nGraph distribution:")
    print(graph_summary.to_string(index=False))
    print("\nDetection results:")
    print(results_df.to_string(index=False))
    print("\nAggregation weights:")
    print(weights_df.to_string(index=False))

    fedavg_row = results_df[results_df["Model"] == "Global HAN FedAvg"]
    a2ia_row = results_df[results_df["Model"] == "Global HAN A2IA"]
    if len(fedavg_row) == 1 and len(a2ia_row) == 1:
        print("\nMain comparison:")
        print(f"FedAvg attack recall: {float(fedavg_row['Attack recall'].iloc[0]):.4f}")
        print(f"A2IA attack recall:   {float(a2ia_row['Attack recall'].iloc[0]):.4f}")
        print(f"FedAvg false negatives: {int(fedavg_row['False negatives'].iloc[0])}")
        print(f"A2IA false negatives:   {int(a2ia_row['False negatives'].iloc[0])}")

    print("Output files generated in:")
    print(out_dir.resolve())


def generate_all_plots(results_df: pd.DataFrame, weights_df: pd.DataFrame, losses_df: pd.DataFrame, out_dir: Path) -> None:
    """Generate all plots used by the proof of concept."""
    plot_recall(results_df, out_dir)
    plot_false_negatives(results_df, out_dir)
    plot_weights(weights_df, out_dir)
    plot_scores(weights_df, out_dir)
    plot_losses(losses_df, out_dir)
