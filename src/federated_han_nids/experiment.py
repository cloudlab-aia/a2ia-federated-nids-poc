"""End-to-end orchestration for the proof of concept."""

import copy
from pathlib import Path

import pandas as pd

from .aggregation import a2ia_aggregate, fedavg_aggregate
from .config import (
    A2IA_LAMBDA,
    A2IA_SCORE_MODE,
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
    MONDAY_CSV,
    N_CLIENT3_ATTACK,
    N_CLIENT_BENIGN,
    N_TEST_ATTACK,
    N_TEST_BENIGN,
    OUTPUT_DIR,
    PREFERRED_FLOW_FEATURES,
    RANDOM_STATE,
    THRESHOLD,
)
from .data_loading import load_and_clean_cicids, safe_sample
from .evaluation import evaluate_model
from .graph_builder import build_hetero_graph, describe_graph
from .model import HANFlowClassifier, initialize_lazy_model
from .training import train_local_model
from .utils import ensure_output_dir, set_seed
from .visualization import generate_all_plots, print_final_summary, save_results_tables


def build_client_dataframes(monday: pd.DataFrame, friday: pd.DataFrame) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Create the local client splits and global test split used in the PoC."""
    benign = monday[monday["y"] == 0].copy()
    attacks = friday[friday["y"] == 1].copy()
    if len(attacks) == 0:
        raise ValueError("No attack rows were found in the Friday CSV file.")

    print("\nAvailable rows:")
    print("Monday benign rows:", len(benign))
    print("Friday attack rows:", len(attacks))

    benign = safe_sample(benign, min(MAX_BENIGN_TOTAL, len(benign)), RANDOM_STATE, "total benign rows")
    attacks = safe_sample(attacks, min(MAX_ATTACK_TOTAL, len(attacks)), RANDOM_STATE, "total attack rows")

    test_benign = safe_sample(benign, N_TEST_BENIGN, 10, "benign test set")
    test_attack = safe_sample(attacks, N_TEST_ATTACK, 11, "attack test set")
    test_df = pd.concat([test_benign, test_attack]).sample(frac=1, random_state=12)

    benign_pool = benign.drop(test_benign.index, errors="ignore")
    attack_pool = attacks.drop(test_attack.index, errors="ignore")

    client1_df = safe_sample(benign_pool, N_CLIENT_BENIGN, 1, "client 1 benign data")
    client2_df = safe_sample(benign_pool, N_CLIENT_BENIGN, 2, "client 2 benign data")
    client3_benign = safe_sample(benign_pool, N_CLIENT_BENIGN, 3, "client 3 benign data")
    client3_attack = safe_sample(attack_pool, N_CLIENT3_ATTACK, 4, "client 3 attack data")
    client3_df = pd.concat([client3_benign, client3_attack]).sample(frac=1, random_state=5)

    clients_df = [client1_df, client2_df, client3_df]
    print("\nTabular client distribution:")
    for i, client_df in enumerate(clients_df, start=1):
        print(f"\nClient {i}:")
        print(client_df["y"].value_counts().sort_index())

    return clients_df, test_df


def run_experiment(output_dir: Path = OUTPUT_DIR) -> None:
    """Run the complete federated HAN proof of concept."""
    set_seed(RANDOM_STATE)
    out_dir = ensure_output_dir(output_dir)

    print("Device:", DEVICE)
    print("A2IA score mode:", A2IA_SCORE_MODE)

    monday = load_and_clean_cicids(str(MONDAY_CSV))
    friday = load_and_clean_cicids(str(FRIDAY_CSV))

    feature_cols = [col for col in PREFERRED_FLOW_FEATURES if col in monday.columns and col in friday.columns]
    if not feature_cols:
        raise ValueError("No common numeric flow features were found between Monday and Friday files.")

    print("\nFlow features used:")
    for col in feature_cols:
        print(f" - {col}")

    clients_df, test_df = build_client_dataframes(monday, friday)

    print("\nBuilding heterogeneous graphs...")
    client_graphs = [build_hetero_graph(df, feature_cols) for df in clients_df]
    test_graph = build_hetero_graph(test_df, feature_cols)

    graph_summary = pd.DataFrame([
        describe_graph("Benign client 1", client_graphs[0]),
        describe_graph("Benign client 2", client_graphs[1]),
        describe_graph("Attacked client 3", client_graphs[2]),
        describe_graph("Global test", test_graph),
    ])
    print("\nGraph summary:")
    print(graph_summary.to_string(index=False))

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
    initialize_lazy_model(global_model, client_graphs[0], DEVICE)

    local_models = []
    all_losses = []
    results = []

    print("\nTraining local HAN models...")
    for i, graph in enumerate(client_graphs, start=1):
        local_model, losses = train_local_model(global_model, graph, LOCAL_EPOCHS, LEARNING_RATE, DEVICE)
        local_models.append(local_model)
        for epoch, loss in enumerate(losses, start=1):
            all_losses.append({"Client": f"Client {i}", "Epoch": epoch, "Loss": loss})
        results.append(evaluate_model(f"Local HAN client {i}", local_model, test_graph, THRESHOLD, DEVICE))

    print("\nAggregating with FedAvg over HAN weight matrices...")
    fedavg_model = copy.deepcopy(global_model)
    fedavg_model = fedavg_aggregate(fedavg_model, local_models)
    results.append(evaluate_model("Global HAN FedAvg", fedavg_model, test_graph, THRESHOLD, DEVICE))

    print("\nAggregating with A2IA over HAN weight matrices...")
    a2ia_model = copy.deepcopy(global_model)
    a2ia_model, weights_a2ia, scores_a2ia, raw_norms = a2ia_aggregate(
        a2ia_model,
        local_models,
        benign_client_indexes=[0, 1],
        lambda_amp=A2IA_LAMBDA,
        score_mode=A2IA_SCORE_MODE,
    )
    results.append(evaluate_model("Global HAN A2IA", a2ia_model, test_graph, THRESHOLD, DEVICE))

    results_df = pd.DataFrame(results)
    for col in ["Accuracy", "Attack precision", "Attack recall", "Attack F1"]:
        results_df[col] = results_df[col].astype(float).round(4)

    weights_df = pd.DataFrame({
        "Client": ["Benign client 1", "Benign client 2", "Attacked client 3"],
        "Delta norm": raw_norms,
        "A2IA score": scores_a2ia,
        "FedAvg weight": [1.0 / len(local_models)] * len(local_models),
        "A2IA weight": weights_a2ia,
    })
    for col in ["Delta norm", "A2IA score", "FedAvg weight", "A2IA weight"]:
        weights_df[col] = weights_df[col].astype(float).round(6)

    losses_df = pd.DataFrame(all_losses)

    save_results_tables(out_dir, graph_summary, results_df, weights_df, losses_df)
    generate_all_plots(results_df, weights_df, losses_df, out_dir)
    print_final_summary(out_dir, graph_summary, results_df, weights_df)

    print("\nGenerated plots:")
    for filename in [
        "attack_recall_han.png",
        "false_negatives_han.png",
        "aggregation_weights_han.png",
        "a2ia_scores_han.png",
        "losses_han.png",
    ]:
        print(f" - {out_dir / filename}")
