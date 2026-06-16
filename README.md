# A2IA Federated NIDS Proof of Concept (PoC)

This repository contains a proof of concept for A2IA. A federated network intrusion detection using a Heterogeneous Attention Network (HAN) over an IP-port heterogeneous graph built from CICIDS2017 flow-level CSV samples. 

The experiment simulates three federated NIDS clients:

1. Client 1 trained only with benign Monday traffic.
2. Client 2 trained only with benign Monday traffic.
3. Client 3 trained with benign Monday traffic plus a controlled amount of Friday DDoS attack traffic.

After local training, the script compares two aggregation strategies:

- **FedAvg**, using equal weights across clients.
- **A2IA**, using the distance from each client update to a benign-update centroid, computed by default over the classifier layers.

The original dataset files are **not included** in this repository. They must be placed locally in the `data/` directory.

## Repository structure

```text
.
├── main.py                         # Main entry point
├── requirements.txt                # pip dependencies
├── data/
│   └── README.md                   # Local dataset placement instructions
├── src/
│   └── federated_han_nids/
│       ├── aggregation.py          # FedAvg and A2IA aggregation logic
│       ├── config.py               # Experiment configuration constants
│       ├── data_loading.py         # CICIDS2017 loading and cleaning functions
│       ├── evaluation.py           # Classification metrics
│       ├── experiment.py           # End-to-end experiment orchestration
│       ├── graph_builder.py        # Heterogeneous graph construction
│       ├── model.py                # HAN edge-classification model
│       ├── training.py             # Local training and prediction utilities
│       └── visualization.py        # CSV outputs and plots
└── results/                        # Generated results directory
```

## Dataset files

Create a local `data/` directory and place the following CICIDS2017 flow CSV files inside it:

```text
data/Monday-WorkingHours.pcap_ISCX.csv
data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

## Installation with pip

I use Python 3.11 because Pytorch give me problems with newer versions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run the proof of concept

```bash
python main.py
```

The program will:

1. Load and clean the Monday and Friday CICIDS2017 CSV flow files.
2. Select the numeric flow features available in both files.
3. Create three simulated federated clients and one global test set.
4. Build IP-port heterogeneous graphs.
5. Train one HAN model per client.
6. Aggregate the local models with FedAvg and A2IA.
7. Evaluate local and global models on the global test graph.
8. Save CSV summaries and plots under `results_han_federated_v2/`.

## Generated outputs

The experiment generates:

```text
results_han_federated_v2/graph_summary.csv
results_han_federated_v2/results_summary.csv
results_han_federated_v2/aggregation_weights.csv
results_han_federated_v2/training_losses.csv
results_han_federated_v2/attack_recall_han.png
results_han_federated_v2/false_negatives_han.png
results_han_federated_v2/aggregation_weights_han.png
results_han_federated_v2/a2ia_scores_han.png
results_han_federated_v2/losses_han.png
```

## Main configuration parameters

Most experiment parameters are defined in `src/federated_han_nids/config.py`, including:

- Dataset file paths.
- Number of benign and attack samples.
- Number of local training epochs.
- Learning rate and weight decay.
- HAN hidden size, output size, number of attention heads and dropout.
- A2IA amplification factor and score mode.
- Decision threshold.

## Dataset and citation notice

This code is intended for research and educational use. The CICIDS2017 files are not redistributed here. Users should obtain the dataset from its original source, comply with the dataset license or terms of use, and cite the dataset appropriately in any derived work.

