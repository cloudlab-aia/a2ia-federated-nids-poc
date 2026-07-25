"""Central configuration for the controlled single-round PoC."""

from pathlib import Path

# CICIDS2017 files are intentionally not included in the repository.  The
# revised experiment uses benign and DDoS rows from the same Friday capture so
# that capture day is not perfectly confounded with class label.
DATA_DIR = Path("data")
FRIDAY_CSV = DATA_DIR / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

OUTPUT_DIR = Path("results")

# Five complete, independent repetitions of data partitioning, model
# initialization and local training.
SEEDS = (42, 43, 44, 45, 46)
DEVICE = "auto"
DETERMINISTIC_TORCH = True

# Upper limits keep the PoC lightweight while leaving enough disjoint rows for
# all partitions.  Unlike the original PoC, requested partition sizes are
# strict: the program stops rather than silently shrinking an experiment.
MAX_BENIGN_TOTAL = 80000
MAX_ATTACK_TOTAL = 20000

N_TEST_BENIGN = 10000
N_TEST_ATTACK = 5000
N_CLIENT_BENIGN = 12000
N_CLIENT3_ATTACK = 2000

# Local training parameters.
LOCAL_EPOCHS = 35
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4

# HAN architecture parameters.
HAN_HIDDEN_CHANNELS = 32
HAN_OUT_CHANNELS = 32
HAN_HEADS = 2
DROPOUT = 0.15

# Aggregation and evaluation parameters.  Lambda=12 is retained as the primary
# configuration from preliminary development and is fixed for all five
# reported seeds.  The additional values characterize sensitivity; they are
# not used to select an "optimal" value from test performance.
A2IA_LAMBDA = 12.0
A2IA_LAMBDA_VALUES = (0.0, 3.0, 6.0, 12.0, 24.0)
THRESHOLD = 0.50
A2IA_SCORE_MODE = "classifier"  # "classifier" projection or the full model.

COLUMN_ALIASES = {
    "src_ip": ["Source IP", "Src IP", "SrcIP", "SourceIP", "src_ip", "source_ip", " Source IP", " Src IP"],
    "dst_ip": ["Destination IP", "Dst IP", "DstIP", "DestinationIP", "dst_ip", "destination_ip", " Destination IP", " Dst IP"],
    "src_port": ["Source Port", "Src Port", "SrcPort", "SourcePort", "src_port", "source_port", " Source Port", " Src Port"],
    "dst_port": ["Destination Port", "Dst Port", "DstPort", "DestinationPort", "dst_port", "destination_port", " Destination Port", " Dst Port"],
    "protocol": ["Protocol", " Protocol", "protocol"],
    "label": ["Label", " Label", "label"],
}

PREFERRED_FLOW_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]
