"""End-to-end orchestration for the repeated, single-round PoC."""

import copy
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd

from .aggregation import a2ia_aggregate, compute_a2ia_diagnostics, fedavg_aggregate
from .config import (
    A2IA_LAMBDA,
    A2IA_LAMBDA_VALUES,
    A2IA_SCORE_MODE,
    DETERMINISTIC_TORCH,
    DEVICE,
    DROPOUT,
    FRIDAY_CSV,
    HAN_HEADS,
    HAN_HIDDEN_CHANNELS,
    HAN_OUT_CHANNELS,
    LEARNING_RATE,
    LOCAL_EPOCHS,
    MAX_ATTACK_TOTAL,
    MAX_BENIGN_TOTAL,
    N_CLIENT3_ATTACK,
    N_CLIENT_BENIGN,
    N_TEST_ATTACK,
    N_TEST_BENIGN,
    OUTPUT_DIR,
    PREFERRED_FLOW_FEATURES,
    SEEDS,
    THRESHOLD,
    WEIGHT_DECAY,
)
from .data_loading import (
    build_disjoint_partitions,
    fit_training_standardizer,
    load_and_clean_cicids,
)
from .evaluation import evaluate_model
from .graph_builder import build_hetero_graph, describe_graph
from .model import HANFlowClassifier, initialize_lazy_model
from .training import train_local_model
from .utils import ensure_output_dir, resolve_device, runtime_versions, set_seed
from .visualization import (
    METRICS,
    build_paired_differences,
    generate_all_plots,
    mean_std_table,
    print_final_summary,
    save_combined_tables,
    save_seed_tables,
)

CLIENT_NAMES = ["Client 1", "Client 2", "Client 3"]
GRAPH_NAMES = [
    "Client 1 (benign-only)",
    "Client 2 (benign-only)",
    "Client 3 (benign + rare DDoS)",
]


def _print_distribution(clients: list[pd.DataFrame], test: pd.DataFrame) -> None:
    print("\nTabular partition distribution:")
    for name, frame in zip(CLIENT_NAMES, clients):
        counts = frame["y"].value_counts().sort_index().to_dict()
        print(f"{name}: benign={counts.get(0, 0)}, attack={counts.get(1, 0)}, total={len(frame)}")
    counts = test["y"].value_counts().sort_index().to_dict()
    print(f"Global test: benign={counts.get(0, 0)}, attack={counts.get(1, 0)}, total={len(test)}")


def _pairwise_frame(seed: int, distances: dict, selected_pair: tuple[int, int]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Seed": seed,
            "Client A": CLIENT_NAMES[pair[0]],
            "Client B": CLIENT_NAMES[pair[1]],
            "Projected update distance": distance,
            "Selected for majority reference": pair == selected_pair,
        }
        for pair, distance in sorted(distances.items())
    ])


def _validated_lambda_values(values: Iterable[float]) -> tuple[float, ...]:
    """Validate and normalize the sensitivity grid while preserving its order."""
    lambda_values = tuple(float(value) for value in values)
    if not lambda_values:
        raise ValueError("At least one lambda value is required.")
    if not all(np.isfinite(value) and value >= 0.0 for value in lambda_values):
        raise ValueError("Lambda values must be finite and non-negative.")
    if len(set(lambda_values)) != len(lambda_values):
        raise ValueError("Lambda values must be unique.")
    if A2IA_LAMBDA not in lambda_values:
        raise ValueError(
            f"The primary A2IA lambda ({A2IA_LAMBDA:g}) must be included in the sensitivity grid."
        )
    return lambda_values


def run_single_seed(
    friday: pd.DataFrame,
    feature_cols: list[str],
    seed: int,
    output_dir: Path,
    device: str,
    local_epochs: int,
    lambda_values: Sequence[float],
) -> Dict[str, pd.DataFrame]:
    """Run one complete repetition, from partitioning through evaluation."""
    print(f"\n\n############################## SEED {seed} ##############################")
    set_seed(seed, deterministic=DETERMINISTIC_TORCH)
    seed_dir = ensure_output_dir(output_dir / f"seed_{seed}")

    clients_df, test_df, partition_audit = build_disjoint_partitions(
        friday=friday,
        seed=seed,
        n_test_benign=N_TEST_BENIGN,
        n_test_attack=N_TEST_ATTACK,
        n_client_benign=N_CLIENT_BENIGN,
        n_client3_attack=N_CLIENT3_ATTACK,
        max_benign_total=MAX_BENIGN_TOTAL,
        max_attack_total=MAX_ATTACK_TOTAL,
    )
    _print_distribution(clients_df, test_df)

    # The same parameters are used for all client graphs and the test graph.
    # The test partition is deliberately excluded from fitting.
    standardizer = fit_training_standardizer(clients_df, feature_cols)
    normalization = standardizer.to_frame(seed)

    print("Building heterogeneous graphs...")
    client_graphs = [build_hetero_graph(frame, feature_cols, standardizer) for frame in clients_df]
    test_graph = build_hetero_graph(test_df, feature_cols, standardizer)
    graph_summary = pd.DataFrame([
        {"Seed": seed, **describe_graph(name, graph)}
        for name, graph in zip([*GRAPH_NAMES, "Global test"], [*client_graphs, test_graph])
    ])
    print(graph_summary.to_string(index=False))

    # All clients start from exactly the same randomly initialized model within
    # this seed.  Each local dropout stream is derived deterministically from it.
    set_seed(seed, deterministic=DETERMINISTIC_TORCH)
    metadata = client_graphs[0].metadata()
    edge_attr_dim = client_graphs[0]["ip", "connects_to", "port"].edge_attr.shape[1]
    global_model = HANFlowClassifier(
        metadata,
        edge_attr_dim,
        HAN_HIDDEN_CHANNELS,
        HAN_OUT_CHANNELS,
        HAN_HEADS,
        DROPOUT,
    )
    initialize_lazy_model(global_model, client_graphs[0], device)

    local_models = []
    losses_rows = []
    result_rows = []
    print("\nTraining local HAN models...")
    for client_index, (client_name, graph) in enumerate(zip(CLIENT_NAMES, client_graphs), start=1):
        training_seed = seed * 1000 + client_index
        set_seed(training_seed, deterministic=DETERMINISTIC_TORCH)
        local_model, losses = train_local_model(
            global_model, graph, epochs=local_epochs, lr=LEARNING_RATE, device=device,
        )
        local_models.append(local_model)
        losses_rows.extend({
            "Seed": seed,
            "Client": client_name,
            "Training seed": training_seed,
            "Epoch": epoch,
            "Loss": loss,
        } for epoch, loss in enumerate(losses, start=1))
        result_rows.append({
            "Seed": seed,
            **evaluate_model(f"Local HAN client {client_index}", local_model, test_graph, THRESHOLD, device),
        })

    sample_counts = [len(frame) for frame in clients_df]
    print("\nAggregating with sample-proportional FedAvg...")
    fedavg_model, fedavg_weights = fedavg_aggregate(copy.deepcopy(global_model), local_models, sample_counts)
    fedavg_metrics = {
        "Seed": seed,
        **evaluate_model("Global HAN FedAvg", fedavg_model, test_graph, THRESHOLD, device),
    }
    result_rows.append(fedavg_metrics)

    print("\nAggregating with label-free majority-consensus A2IA...")
    diagnostics = compute_a2ia_diagnostics(
        global_model,
        local_models,
        sample_counts=sample_counts,
        score_mode=A2IA_SCORE_MODE,
    )
    a2ia_scores, projected_norms, consensus_pair, pairwise_distances = diagnostics

    lambda_result_rows = []
    lambda_weight_rows = []
    primary_a2ia_weights = None
    for lambda_amp in lambda_values:
        a2ia_model, a2ia_weights, *_ = a2ia_aggregate(
            copy.deepcopy(global_model),
            local_models,
            sample_counts=sample_counts,
            lambda_amp=lambda_amp,
            score_mode=A2IA_SCORE_MODE,
            diagnostics=diagnostics,
            verbose=lambda_amp == A2IA_LAMBDA,
        )
        metrics = evaluate_model(
            f"Global HAN A2IA (lambda={lambda_amp:g})",
            a2ia_model,
            test_graph,
            THRESHOLD,
            device,
        )
        lambda_result_rows.append({
            "Seed": seed,
            "A2IA lambda": lambda_amp,
            **{key: value for key, value in metrics.items() if key != "Model"},
        })
        lambda_weight_rows.extend({
            "Seed": seed,
            "A2IA lambda": lambda_amp,
            "Client": client_name,
            "Training samples": sample_count,
            "A2IA score": score,
            "A2IA weight": weight,
        } for client_name, sample_count, score, weight in zip(
            CLIENT_NAMES,
            sample_counts,
            a2ia_scores,
            a2ia_weights,
        ))

        if lambda_amp == 0.0:
            if not np.array_equal(a2ia_weights, fedavg_weights):
                raise RuntimeError("The lambda=0 A2IA weights do not exactly match FedAvg.")
            for metric in METRICS:
                if not np.isclose(float(metrics[metric]), float(fedavg_metrics[metric]), rtol=0.0, atol=0.0):
                    raise RuntimeError(
                        f"The lambda=0 A2IA result does not exactly match FedAvg for {metric}."
                    )

        if lambda_amp == A2IA_LAMBDA:
            primary_a2ia_weights = a2ia_weights
            result_rows.append({
                "Seed": seed,
                **metrics,
                "Model": "Global HAN A2IA",
            })

    if primary_a2ia_weights is None:
        raise RuntimeError("The primary A2IA result was not generated.")

    results = pd.DataFrame(result_rows)
    weights = pd.DataFrame({
        "Seed": seed,
        "Client": CLIENT_NAMES,
        "Training samples": sample_counts,
        "Projected delta norm": projected_norms,
        "A2IA score": a2ia_scores,
        "FedAvg weight": fedavg_weights,
        "A2IA weight": primary_a2ia_weights,
    })
    lambda_sensitivity = pd.DataFrame(lambda_result_rows)
    lambda_weights = pd.DataFrame(lambda_weight_rows)
    selected_names = f"{CLIENT_NAMES[consensus_pair[0]]}-{CLIENT_NAMES[consensus_pair[1]]}"
    consensus = pd.DataFrame([{
        "Seed": seed,
        "Selected pair": selected_names,
        "Selected C1-C2": set(consensus_pair) == {0, 1},
        "A2IA score projection": A2IA_SCORE_MODE,
        "A2IA lambda": A2IA_LAMBDA,
    }])
    pairwise = _pairwise_frame(seed, pairwise_distances, consensus_pair)
    losses = pd.DataFrame(losses_rows)

    save_seed_tables(
        seed_dir,
        graph_summary,
        results,
        weights,
        losses,
        consensus,
        pairwise,
        partition_audit,
        normalization,
        lambda_sensitivity,
        lambda_weights,
    )
    return {
        "graph_summary": graph_summary,
        "results": results,
        "weights": weights,
        "losses": losses,
        "consensus": consensus,
        "pairwise": pairwise,
        "partition_audit": partition_audit,
        "normalization": normalization,
        "lambda_sensitivity": lambda_sensitivity,
        "lambda_weights": lambda_weights,
    }


def run_experiment(
    output_dir: Path = OUTPUT_DIR,
    friday_csv: Path = FRIDAY_CSV,
    seeds: Iterable[int] = SEEDS,
    local_epochs: int = LOCAL_EPOCHS,
    lambda_values: Iterable[float] = A2IA_LAMBDA_VALUES,
) -> None:
    """Run five complete seeds and report paired cross-seed evidence."""
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds:
        raise ValueError("At least one seed is required.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique so that per-seed output directories are not overwritten.")
    if local_epochs <= 0:
        raise ValueError("Local epochs must be positive.")
    lambda_values = _validated_lambda_values(lambda_values)
    out_dir = ensure_output_dir(Path(output_dir))
    device = resolve_device(DEVICE)

    print("Scope: controlled, honest-client, single-round, three-client non-IID PoC")
    print("Device:", device)
    print("Seeds:", seeds)
    print("A2IA score projection:", A2IA_SCORE_MODE)
    print("Primary A2IA lambda:", A2IA_LAMBDA)
    print("Lambda sensitivity grid:", lambda_values)
    friday = load_and_clean_cicids(str(friday_csv))
    feature_cols = [column for column in PREFERRED_FLOW_FEATURES if column in friday.columns]
    if not feature_cols:
        raise ValueError("No preferred numeric flow features were found in the Friday file.")
    print(f"Flow features used ({len(feature_cols)}):")
    for column in feature_cols:
        print(f" - {column}")

    by_seed = [
        run_single_seed(friday, feature_cols, seed, out_dir, device, local_epochs, lambda_values)
        for seed in seeds
    ]
    combined = {
        key: pd.concat([result[key] for result in by_seed], ignore_index=True)
        for key in by_seed[0]
    }
    results_summary = mean_std_table(combined["results"], "Model", METRICS)
    weights_summary = mean_std_table(
        combined["weights"],
        "Client",
        ["Training samples", "Projected delta norm", "A2IA score", "FedAvg weight", "A2IA weight"],
    )
    paired_differences, paired_summary = build_paired_differences(combined["results"])
    lambda_sensitivity_summary = mean_std_table(
        combined["lambda_sensitivity"],
        "A2IA lambda",
        METRICS,
    )
    lambda_weights_summary = (
        combined["lambda_weights"]
        .groupby(["A2IA lambda", "Client"], sort=False)[["A2IA weight"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    lambda_weights_summary.columns = [
        "A2IA lambda",
        "Client",
        "A2IA weight mean",
        "A2IA weight std",
    ]
    consensus_counts = (
        combined["consensus"].groupby("Selected pair", sort=False)
        .size()
        .rename("Selection count")
        .reset_index()
    )
    consensus_counts["Selection fraction"] = consensus_counts["Selection count"] / len(seeds)

    manifest = {
        "scope": "Controlled single-round three-client non-IID experiment with honest participants",
        "out_of_scope": [
            "Byzantine clients", "model poisoning", "collusion", "multi-round convergence",
            "secure aggregation or PAHE", "additional attack families", "additional datasets",
        ],
        "data": {
            "file": str(friday_csv),
            "classes": "BENIGN and DDoS from the same Friday capture",
            "partitions_disjoint": True,
            "test_benign": N_TEST_BENIGN,
            "test_attack": N_TEST_ATTACK,
            "benign_per_client": N_CLIENT_BENIGN,
            "attacks_client_3": N_CLIENT3_ATTACK,
        },
        "experiment": {
            "seeds": list(seeds),
            "local_epochs": local_epochs,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "threshold": THRESHOLD,
            "device": device,
            "deterministic_torch_requested": DETERMINISTIC_TORCH,
            "local_models_reused_across_lambda_values": True,
        },
        "model": {
            "type": "two-layer HANConv-based heterogeneous edge classifier",
            "hidden_channels": HAN_HIDDEN_CHANNELS,
            "out_channels": HAN_OUT_CHANNELS,
            "heads": HAN_HEADS,
            "dropout": DROPOUT,
        },
        "aggregation": {
            "fedavg": "sample proportional",
            "a2ia_score_projection": A2IA_SCORE_MODE,
            "a2ia_reference": "sample-weighted centroid of closest projected-update pair",
            "a2ia_primary_lambda": A2IA_LAMBDA,
            "a2ia_lambda_sensitivity_values": list(lambda_values),
            "lambda_analysis_purpose": (
                "Sensitivity characterization only; not test-set selection of an optimal value"
            ),
            "primary_lambda_provenance": (
                "Retained from preliminary exploratory development and fixed for all reported seeds"
            ),
            "lambda_zero_equals_fedavg": True,
        },
        "runtime": runtime_versions(),
    }
    tables = {
        "graph_summary_by_seed.csv": combined["graph_summary"],
        "results_by_seed.csv": combined["results"],
        "results_mean_std.csv": results_summary,
        "aggregation_weights_by_seed.csv": combined["weights"],
        "aggregation_weights_mean_std.csv": weights_summary,
        "training_losses_by_seed.csv": combined["losses"],
        "consensus_selection_by_seed.csv": combined["consensus"],
        "consensus_selection_counts.csv": consensus_counts,
        "pairwise_update_distances_by_seed.csv": combined["pairwise"],
        "partition_audit_by_seed.csv": combined["partition_audit"],
        "normalization_parameters_by_seed.csv": combined["normalization"],
        "paired_differences_by_seed.csv": paired_differences,
        "paired_differences_mean_std.csv": paired_summary,
        "lambda_sensitivity_by_seed.csv": combined["lambda_sensitivity"],
        "lambda_sensitivity_mean_std.csv": lambda_sensitivity_summary,
        "lambda_weights_by_seed.csv": combined["lambda_weights"],
        "lambda_weights_mean_std.csv": lambda_weights_summary,
    }
    save_combined_tables(out_dir, tables, manifest)
    generate_all_plots(
        results_summary,
        combined["weights"],
        combined["losses"],
        paired_differences,
        lambda_sensitivity_summary,
        lambda_weights_summary,
        out_dir,
    )
    print_final_summary(
        out_dir,
        results_summary,
        paired_summary,
        combined["consensus"],
        lambda_sensitivity_summary,
    )
