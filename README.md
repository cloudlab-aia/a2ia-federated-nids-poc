# A2IA Federated NIDS Proof of Concept

This repository contains the experiment for the NGEN-AI A2IA paper. It
has a deliberately narrow objective: demonstrate rare-signal dilution in a
controlled, **single-round, three-client non-IID setting with honest
participants**. The main experiment retains \(\lambda=12\), while a compact
five-value sensitivity analysis checks whether the observed behavior depends
on that single amplification setting.

The model is a two-layer `HANConv`-based heterogeneous edge classifier over an
IP-port graph derived from CICIDS2017 flow rows. A flow is a labelled edge; its
numeric flow fields and protocol are edge attributes. Each node type receives
one incoming relation, so this PoC does not claim to demonstrate competition
among multiple semantic metapaths.

## Experimental scenario

All samples come from
`Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`, removing the original
Monday-versus-Friday class confound.

| Partition | Benign flows | DDoS flows | Total |
|---|---:|---:|---:|
| Client 1 | 12,000 | 0 | 12,000 |
| Client 2 | 12,000 | 0 | 12,000 |
| Client 3 | 12,000 | 2,000 | 14,000 |
| Global test | 10,000 | 5,000 | 15,000 |

The four partitions are sampled without replacement and audited by stable CSV
row identifier. The complete experiment is repeated for seeds 42–46. Each seed
controls the partition, common model initialization and derived local training
randomness.

## Aggregation

Standard FedAvg uses sample-proportional weights:

\[
p_k=\frac{n_k}{\sum_j n_j}.
\]

For the configured client sizes, these are approximately 0.315789, 0.315789
and 0.368421.

A2IA first projects each client update onto the classifier tensors, finds the
closest pair without using client labels, and constructs their sample-weighted
majority-consensus reference. If \(s_k\) is a client's distance from that
reference and \(\tilde{s}_k=s_k/\max_j(s_j)\), then:

\[
\omega_k=\frac{p_k(1+\lambda\tilde{s}_k)}
                {\sum_j p_j(1+\lambda\tilde{s}_j)}.
\]

This makes `lambda = 0` exactly equivalent to FedAvg. The closest-pair rule is
a controlled-setting majority heuristic, **not** a defense against Byzantine
or colluding clients.

## Lambda sensitivity analysis

The default run evaluates:

\[
\lambda \in \{0,3,6,12,24\}.
\]

`lambda = 0` is an executable consistency control and must reproduce FedAvg
exactly. Values 3 and 6 represent moderate amplification, 12 is the primary
configuration retained from preliminary exploratory development, and 24 tests
a stronger setting. The purpose of this grid is to characterize sensitivity,
not to select an optimal lambda from test-set performance.

Within each seed, the client partitions, common initialization and three
locally trained models are identical for every lambda value. The
lambda-independent projected updates, closest pair, reference and A2IA scores
are computed once; only the aggregation weights and resulting global model
change. Consequently, the sensitivity comparison adds aggregation and
evaluation work but does not retrain the local HAN models.

## Normalization

Heavy-tailed flow fields first receive a deterministic signed `log1p`
transform. For every seed, one z-score is then obtained by aggregating count,
mean and centred sum of squares from the three client training partitions and
is reused for all client and test graphs. The test partition never contributes
normalization statistics. In a real privacy-preserving deployment, these
summaries would still need a suitable secure aggregation protocol.

## Repository structure

```text
.
├── main.py
├── requirements.txt
├── data/
│   └── README.md
├── src/federated_han_nids/
│   ├── aggregation.py
│   ├── config.py
│   ├── data_loading.py
│   ├── evaluation.py
│   ├── experiment.py
│   ├── graph_builder.py
│   ├── model.py
│   ├── training.py
│   ├── utils.py
│   ├── visualization.py
│   └── weighting.py
├── tests/
└── results/
```

## Dataset

Obtain CICIDS2017 from its original source and place this file locally:

```text
data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

The dataset is not included in this repository.

## Reproducible installation

The pinned environment targets Python 3.11. PyTorch 2.2.2 is retained because
it supports Intel macOS x86_64, as well as Linux. On an Intel Mac or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

Run the predefined five-seed experiment:

```bash
python main.py
```

Optional command-line overrides are available for reproducibility checks:

```bash
python main.py --seeds 42 43 44 45 46 --epochs 35 \
  --friday-csv data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv \
  --output-dir results
```

Do not select `A2IA_LAMBDA` from test performance. Its value is fixed in
`src/federated_han_nids/config.py` for the main result. The default sensitivity
grid can be reproduced explicitly:

```bash
python main.py --lambda-values 0 3 6 12 24
```

The primary value 12 must be present in any custom grid so that the main
FedAvg-versus-A2IA result remains available.

## Generated evidence

Each `results/seed_<seed>/` directory contains the unrounded metrics, graph
summary, training losses, aggregation weights, pairwise update distances,
selected consensus pair, partition-overlap audit and fitted normalization
parameters for that seed.

The root `results/` directory contains:

- `results_by_seed.csv` and `results_mean_std.csv`;
- `aggregation_weights_by_seed.csv` and
  `aggregation_weights_mean_std.csv`;
- `paired_differences_by_seed.csv` and
  `paired_differences_mean_std.csv`;
- `lambda_sensitivity_by_seed.csv` and
  `lambda_sensitivity_mean_std.csv`;
- `lambda_weights_by_seed.csv` and `lambda_weights_mean_std.csv`;
- `consensus_selection_by_seed.csv`;
- `consensus_selection_counts.csv`;
- `partition_audit_by_seed.csv`;
- `normalization_parameters_by_seed.csv`;
- `run_manifest.json`, including configuration and exact runtime versions;
- mean ± SD plots, a per-seed paired recall plot, and lambda-sensitivity plots
  for detection metrics and aggregation weights.

Each `seed_<seed>/` directory also contains `lambda_sensitivity.csv` and
`lambda_weights.csv`. Generated result files are intentionally eligible for
Git tracking so that the exact evidence reported in the paper can be committed.
Run the full experiment before publishing the repository.

Run the claims-critical tests with Python's built-in test runner:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Scope limitations

This code simulates one aggregation round after 35 local full-graph Adam
epochs. It aggregates local model states/updates, not per-batch gradients. It
does not implement PAHE, secure aggregation, network communication, Byzantine
robustness, poisoning defenses or collusion resistance. Multi-round behavior,
additional clients, attack families, prevalence levels, datasets, graph
schemas and HGNN baselines are reserved for future work.
