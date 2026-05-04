import os
import glob
import numpy  as np
import pandas as pd


def load_and_merge_csvs(data_dir: str, sample_frac: float = 1.0) -> pd.DataFrame:
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))

    if not csv_files:
        print("No CSVs found — generating synthetic demo dataset.")
        return _generate_synthetic_data()

    dfs = []
    for f in sorted(csv_files):
        print(f"      Reading: {os.path.basename(f)}")
        chunk = pd.read_csv(f, low_memory=False)
        dfs.append(chunk)

    df = pd.concat(dfs, ignore_index=True)

    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        label_col = [c for c in df.columns if "label" in c.lower()]
        if label_col:
            df.rename(columns={label_col[0]: "Label"}, inplace=True)

    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42).reset_index(drop=True)

    return df

ATTACK_LABELS = [
    "BENIGN", "DoS Hulk", "PortScan", "DDoS",
    "DoS GoldenEye", "FTP-Patator", "SSH-Patator",
    "DoS slowloris", "DoS Slowhttptest", "Bot",
    "Web Attack – Brute Force", "Web Attack – XSS",
    "Infiltration", "Web Attack – Sql Injection", "Heartbleed",
]

N_FEATURES = 78  
N_SAMPLES  = 20_000


def _generate_synthetic_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)

    weights = [0.50, 0.10, 0.10, 0.08, 0.04, 0.03, 0.03,
               0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01]
    labels  = rng.choice(ATTACK_LABELS, size=N_SAMPLES, p=weights)

    feature_names = [
        "Destination Port", "Flow Duration", "Total Fwd Packets",
        "Total Backward Packets", "Total Length of Fwd Packets",
        "Total Length of Bwd Packets", "Fwd Packet Length Max",
        "Fwd Packet Length Min", "Fwd Packet Length Mean",
        "Fwd Packet Length Std", "Bwd Packet Length Max",
        "Bwd Packet Length Min", "Bwd Packet Length Mean",
        "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s",
        "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
        "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max",
        "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std",
        "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags",
        "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length",
        "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
        "Min Packet Length", "Max Packet Length", "Packet Length Mean",
        "Packet Length Std", "Packet Length Variance", "FIN Flag Count",
        "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
        "ACK Flag Count", "URG Flag Count", "CWE Flag Count",
        "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
        "Avg Fwd Segment Size", "Avg Bwd Segment Size",
        "Fwd Header Length.1", "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk",
        "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk",
        "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes",
        "Subflow Bwd Packets", "Subflow Bwd Bytes", "Init_Win_bytes_forward",
        "Init_Win_bytes_backward", "act_data_pkt_fwd",
        "min_seg_size_forward", "Active Mean", "Active Std",
        "Active Max", "Active Min", "Idle Mean", "Idle Std",
        "Idle Max", "Idle Min",
    ]

    data = rng.exponential(scale=100, size=(N_SAMPLES, len(feature_names)))
    label_idx = np.array([ATTACK_LABELS.index(l) for l in labels])
    for i, l in enumerate(labels):
        noise_scale = 50 if l == "BENIGN" else (200 + ATTACK_LABELS.index(l) * 30)
        data[i] += rng.normal(0, noise_scale, len(feature_names))

    df = pd.DataFrame(data, columns=feature_names)
    df["Label"] = labels
    return df
