"""Persistence, aggregation and plots for the repeated-seed experiment."""

import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = [
    "Accuracy", "Attack precision", "Attack recall", "Attack F1",
    "False positives", "False negatives",
]


def mean_std_table(frame: pd.DataFrame, group_column: str, metrics: list[str]) -> pd.DataFrame:
    """Return a flat mean/std table suitable for CSV and manuscript use."""
    summary = frame.groupby(group_column, sort=False)[metrics].agg(["mean", "std"]).reset_index()
    summary.columns = [
        group_column if column[0] == group_column else f"{column[0]} {column[1]}"
        for column in summary.columns
    ]
    return summary


def build_paired_differences(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute paired A2IA-minus-FedAvg differences within every seed."""
    rows = []
    for seed, seed_results in results.groupby("Seed", sort=True):
        fedavg = seed_results[seed_results["Model"] == "Global HAN FedAvg"].iloc[0]
        a2ia = seed_results[seed_results["Model"] == "Global HAN A2IA"].iloc[0]
        row = {"Seed": int(seed)}
        for metric in METRICS:
            row[f"{metric} difference (A2IA-FedAvg)"] = float(a2ia[metric]) - float(fedavg[metric])
        rows.append(row)
    differences = pd.DataFrame(rows)
    numeric = [column for column in differences.columns if column != "Seed"]
    summary = pd.DataFrame({
        "Metric": numeric,
        "Mean paired difference": [differences[column].mean() for column in numeric],
        "Std paired difference": [differences[column].std(ddof=1) for column in numeric],
    })
    return differences, summary


def save_seed_tables(
    out_dir: Path,
    graph_summary: pd.DataFrame,
    results: pd.DataFrame,
    weights: pd.DataFrame,
    losses: pd.DataFrame,
    consensus: pd.DataFrame,
    pairwise: pd.DataFrame,
    partition_audit: pd.DataFrame,
    normalization: pd.DataFrame,
    lambda_sensitivity: pd.DataFrame,
    lambda_weights: pd.DataFrame,
) -> None:
    """Save complete, unrounded evidence for one seed."""
    graph_summary.to_csv(out_dir / "graph_summary.csv", index=False)
    results.to_csv(out_dir / "results_summary.csv", index=False)
    weights.to_csv(out_dir / "aggregation_weights.csv", index=False)
    losses.to_csv(out_dir / "training_losses.csv", index=False)
    consensus.to_csv(out_dir / "consensus_selection.csv", index=False)
    pairwise.to_csv(out_dir / "pairwise_update_distances.csv", index=False)
    partition_audit.to_csv(out_dir / "partition_audit.csv", index=False)
    normalization.to_csv(out_dir / "normalization_parameters.csv", index=False)
    lambda_sensitivity.to_csv(out_dir / "lambda_sensitivity.csv", index=False)
    lambda_weights.to_csv(out_dir / "lambda_weights.csv", index=False)


def save_combined_tables(out_dir: Path, tables: Dict[str, pd.DataFrame], manifest: dict) -> None:
    """Save all cross-seed tables and a machine-readable run manifest."""
    for filename, frame in tables.items():
        frame.to_csv(out_dir / filename, index=False)
    with (out_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)


def _bar_with_error(frame: pd.DataFrame, label: str, mean: str, std: str, ylabel: str, title: str, path: Path) -> None:
    error = frame[std].fillna(0.0).to_numpy()
    plt.figure(figsize=(9, 5))
    plt.bar(frame[label], frame[mean], yerr=error, capsize=4)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def generate_all_plots(
    results_summary: pd.DataFrame,
    weights: pd.DataFrame,
    losses: pd.DataFrame,
    paired_differences: pd.DataFrame,
    lambda_sensitivity_summary: pd.DataFrame,
    lambda_weights_summary: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Generate mean/std plots across seeds."""
    _bar_with_error(
        results_summary, "Model", "Attack recall mean", "Attack recall std",
        "Attack recall", "Attack recall across seeds (mean ± SD)", out_dir / "attack_recall_han.png",
    )
    _bar_with_error(
        results_summary, "Model", "False negatives mean", "False negatives std",
        "False negatives", "False negatives across seeds (mean ± SD)", out_dir / "false_negatives_han.png",
    )

    weight_summary = mean_std_table(weights, "Client", ["FedAvg weight", "A2IA weight", "A2IA score"])
    x = np.arange(len(weight_summary))
    width = 0.36
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, weight_summary["FedAvg weight mean"], width,
            yerr=weight_summary["FedAvg weight std"].fillna(0.0), capsize=4, label="FedAvg")
    plt.bar(x + width / 2, weight_summary["A2IA weight mean"], width,
            yerr=weight_summary["A2IA weight std"].fillna(0.0), capsize=4, label="A2IA")
    plt.xticks(x, weight_summary["Client"], rotation=25, ha="right")
    plt.ylabel("Aggregation weight")
    plt.title("Aggregation weights across seeds (mean ± SD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "aggregation_weights_han.png", dpi=300)
    plt.close()

    _bar_with_error(
        weight_summary, "Client", "A2IA score mean", "A2IA score std",
        "Distance to majority reference", "A2IA projected-update score (mean ± SD)",
        out_dir / "a2ia_scores_han.png",
    )

    loss_summary = losses.groupby(["Client", "Epoch"], sort=False)["Loss"].agg(["mean", "std"]).reset_index()
    plt.figure(figsize=(8, 5))
    for client, sub in loss_summary.groupby("Client", sort=False):
        x_values = sub["Epoch"].to_numpy(dtype=float)
        mean_values = sub["mean"].to_numpy(dtype=float)
        std_values = sub["std"].fillna(0.0).to_numpy(dtype=float)
        plt.plot(x_values, mean_values, label=client)
        plt.fill_between(x_values, mean_values - std_values, mean_values + std_values, alpha=0.15)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Local HAN training loss across seeds")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "losses_han.png", dpi=300)
    plt.close()

    recall_column = "Attack recall difference (A2IA-FedAvg)"
    plt.figure(figsize=(7, 4))
    colors = ["tab:blue" if value >= 0 else "tab:red" for value in paired_differences[recall_column]]
    plt.bar(paired_differences["Seed"].astype(str), paired_differences[recall_column], color=colors)
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Seed")
    plt.ylabel("Paired recall difference")
    plt.title("A2IA − FedAvg attack recall by seed")
    plt.tight_layout()
    plt.savefig(out_dir / "paired_recall_difference_han.png", dpi=300)
    plt.close()

    lambda_x = lambda_sensitivity_summary["A2IA lambda"].to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    sensitivity_panels = [
        ("Attack recall", "Attack recall", (0.0, 1.05)),
        ("False negatives", "False negatives", None),
        ("Accuracy", "Accuracy", (0.0, 1.05)),
    ]
    for axis, (metric, ylabel, ylim) in zip(axes, sensitivity_panels):
        axis.errorbar(
            lambda_x,
            lambda_sensitivity_summary[f"{metric} mean"].to_numpy(dtype=float),
            yerr=lambda_sensitivity_summary[f"{metric} std"].fillna(0.0).to_numpy(dtype=float),
            marker="o",
            capsize=4,
        )
        axis.set_xlabel(r"$\lambda$")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        if ylim is not None:
            axis.set_ylim(*ylim)
    fig.suptitle("A2IA sensitivity across seeds (mean ± SD)")
    fig.tight_layout()
    fig.savefig(out_dir / "lambda_sensitivity_han.png", dpi=300)
    plt.close(fig)

    plt.figure(figsize=(8, 5))
    for client, sub in lambda_weights_summary.groupby("Client", sort=False):
        plt.errorbar(
            sub["A2IA lambda"].to_numpy(dtype=float),
            sub["A2IA weight mean"].to_numpy(dtype=float),
            yerr=sub["A2IA weight std"].fillna(0.0).to_numpy(dtype=float),
            marker="o",
            capsize=4,
            label=client,
        )
    plt.xlabel(r"$\lambda$")
    plt.ylabel("A2IA aggregation weight")
    plt.title("Aggregation-weight sensitivity across seeds")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "lambda_weights_han.png", dpi=300)
    plt.close()


def print_final_summary(
    out_dir: Path,
    results_summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    consensus: pd.DataFrame,
    lambda_sensitivity_summary: pd.DataFrame,
) -> None:
    """Print the claims-relevant cross-seed summary."""
    print("\n\n============================================================")
    print("FINAL SUMMARY: CONTROLLED SINGLE-ROUND FEDERATED HAN POC")
    print("============================================================")
    print("\nDetection results (mean ± sample SD):")
    print(results_summary.to_string(index=False))
    print("\nPaired A2IA-minus-FedAvg differences:")
    print(paired_summary.to_string(index=False))
    print("\nA2IA lambda sensitivity (mean ± sample SD):")
    print(lambda_sensitivity_summary.to_string(index=False))
    selected_count = int(consensus["Selected C1-C2"].sum())
    print(f"\nClosest-pair selector chose C1-C2 in {selected_count}/{len(consensus)} seeds.")
    print("\nOutput files generated in:")
    print(out_dir.resolve())
