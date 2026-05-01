"""
generate_sample_data.py
-----------------------
Generates a realistic synthetic dataset that mirrors CICIDS2017 feature
distributions. Run this if you don't have the real dataset yet.
Real dataset: https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

ATTACK_CLASSES = {
    "BENIGN":        0.70,
    "DoS Hulk":      0.08,
    "PortScan":      0.07,
    "DDoS":          0.05,
    "DoS GoldenEye": 0.03,
    "FTP-Patator":   0.02,
    "SSH-Patator":   0.02,
    "DoS slowloris": 0.01,
    "Web Attack":    0.01,
    "Bot":           0.005,
    "Infiltration":  0.003,
    "Heartbleed":    0.002,
}

FEATURES = [
    "Flow Duration","Total Fwd Packets","Total Backward Packets",
    "Total Length of Fwd Packets","Total Length of Bwd Packets",
    "Fwd Packet Length Max","Fwd Packet Length Min","Fwd Packet Length Mean","Fwd Packet Length Std",
    "Bwd Packet Length Max","Bwd Packet Length Min","Bwd Packet Length Mean","Bwd Packet Length Std",
    "Flow Bytes/s","Flow Packets/s",
    "Flow IAT Mean","Flow IAT Std","Flow IAT Max","Flow IAT Min",
    "Fwd IAT Total","Fwd IAT Mean","Fwd IAT Std","Fwd IAT Max","Fwd IAT Min",
    "Bwd IAT Total","Bwd IAT Mean","Bwd IAT Std","Bwd IAT Max","Bwd IAT Min",
    "Fwd PSH Flags","Bwd PSH Flags","Fwd URG Flags","Bwd URG Flags",
    "Fwd Header Length","Bwd Header Length",
    "Fwd Packets/s","Bwd Packets/s",
    "Min Packet Length","Max Packet Length","Packet Length Mean","Packet Length Std","Packet Length Variance",
    "FIN Flag Count","SYN Flag Count","RST Flag Count","PSH Flag Count",
    "ACK Flag Count","URG Flag Count","CWE Flag Count","ECE Flag Count",
    "Down/Up Ratio","Average Packet Size","Avg Fwd Segment Size","Avg Bwd Segment Size",
    "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk","Fwd Avg Packets/Bulk","Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk","Bwd Avg Packets/Bulk","Bwd Avg Bulk Rate",
    "Subflow Fwd Packets","Subflow Fwd Bytes","Subflow Bwd Packets","Subflow Bwd Bytes",
    "Init_Win_bytes_forward","Init_Win_bytes_backward",
    "act_data_pkt_fwd","min_seg_size_forward",
    "Active Mean","Active Std","Active Max","Active Min",
    "Idle Mean","Idle Std","Idle Max","Idle Min",
]

def _base_features():
    """Generate one row of base benign-like features."""
    d = {}
    d["Flow Duration"]            = np.random.exponential(100000)
    d["Total Fwd Packets"]        = np.random.poisson(10) + 1
    d["Total Backward Packets"]   = np.random.poisson(8) + 1
    fwd_len = np.random.exponential(500)
    bwd_len = np.random.exponential(400)
    d["Total Length of Fwd Packets"] = fwd_len
    d["Total Length of Bwd Packets"] = bwd_len
    d["Fwd Packet Length Max"]    = fwd_len * np.random.uniform(0.5, 1.0)
    d["Fwd Packet Length Min"]    = fwd_len * np.random.uniform(0.0, 0.1)
    d["Fwd Packet Length Mean"]   = fwd_len * np.random.uniform(0.2, 0.6)
    d["Fwd Packet Length Std"]    = fwd_len * np.random.uniform(0.0, 0.3)
    d["Bwd Packet Length Max"]    = bwd_len * np.random.uniform(0.5, 1.0)
    d["Bwd Packet Length Min"]    = bwd_len * np.random.uniform(0.0, 0.1)
    d["Bwd Packet Length Mean"]   = bwd_len * np.random.uniform(0.2, 0.6)
    d["Bwd Packet Length Std"]    = bwd_len * np.random.uniform(0.0, 0.3)
    dur = max(d["Flow Duration"], 1)
    total_bytes = fwd_len + bwd_len
    total_pkts  = d["Total Fwd Packets"] + d["Total Backward Packets"]
    d["Flow Bytes/s"]    = total_bytes / dur * 1e6
    d["Flow Packets/s"]  = total_pkts  / dur * 1e6
    iat = np.random.exponential(10000)
    d["Flow IAT Mean"]   = iat
    d["Flow IAT Std"]    = iat * np.random.uniform(0, 1)
    d["Flow IAT Max"]    = iat * np.random.uniform(1, 5)
    d["Flow IAT Min"]    = iat * np.random.uniform(0, 0.5)
    for prefix in ["Fwd", "Bwd"]:
        t = np.random.exponential(50000)
        m = t / max(d[f"Total {prefix} Packets"] if prefix=="Fwd" else d["Total Backward Packets"], 1)
        d[f"{prefix} IAT Total"] = t
        d[f"{prefix} IAT Mean"]  = m
        d[f"{prefix} IAT Std"]   = m * np.random.uniform(0, 0.8)
        d[f"{prefix} IAT Max"]   = m * np.random.uniform(1, 3)
        d[f"{prefix} IAT Min"]   = m * np.random.uniform(0, 0.3)
    for f in ["Fwd PSH Flags","Bwd PSH Flags","Fwd URG Flags","Bwd URG Flags"]:
        d[f] = np.random.randint(0, 2)
    d["Fwd Header Length"]  = np.random.randint(20, 60)
    d["Bwd Header Length"]  = np.random.randint(20, 60)
    d["Fwd Packets/s"]      = d["Total Fwd Packets"] / dur * 1e6
    d["Bwd Packets/s"]      = d["Total Backward Packets"] / dur * 1e6
    pkt_len = np.random.exponential(300)
    d["Min Packet Length"]       = pkt_len * 0.1
    d["Max Packet Length"]       = pkt_len * 2
    d["Packet Length Mean"]      = pkt_len
    d["Packet Length Std"]       = pkt_len * 0.4
    d["Packet Length Variance"]  = (pkt_len * 0.4) ** 2
    d["FIN Flag Count"] = np.random.randint(0, 2)
    d["SYN Flag Count"] = np.random.randint(0, 3)
    d["RST Flag Count"] = np.random.randint(0, 2)
    d["PSH Flag Count"] = np.random.randint(0, 3)
    d["ACK Flag Count"] = np.random.randint(0, 5)
    d["URG Flag Count"] = 0
    d["CWE Flag Count"] = 0
    d["ECE Flag Count"] = 0
    d["Down/Up Ratio"]           = bwd_len / max(fwd_len, 1)
    d["Average Packet Size"]     = total_bytes / max(total_pkts, 1)
    d["Avg Fwd Segment Size"]    = d["Fwd Packet Length Mean"]
    d["Avg Bwd Segment Size"]    = d["Bwd Packet Length Mean"]
    d["Fwd Header Length.1"]     = d["Fwd Header Length"]
    for f in ["Fwd Avg Bytes/Bulk","Fwd Avg Packets/Bulk","Fwd Avg Bulk Rate",
              "Bwd Avg Bytes/Bulk","Bwd Avg Packets/Bulk","Bwd Avg Bulk Rate"]:
        d[f] = 0
    d["Subflow Fwd Packets"] = d["Total Fwd Packets"]
    d["Subflow Fwd Bytes"]   = fwd_len
    d["Subflow Bwd Packets"] = d["Total Backward Packets"]
    d["Subflow Bwd Bytes"]   = bwd_len
    d["Init_Win_bytes_forward"]  = np.random.choice([65535, 8192, 4096, 512])
    d["Init_Win_bytes_backward"] = np.random.choice([65535, 8192, 4096, 512])
    d["act_data_pkt_fwd"]        = np.random.randint(1, 10)
    d["min_seg_size_forward"]    = 20
    active = np.random.exponential(50000)
    d["Active Mean"] = active
    d["Active Std"]  = active * 0.2
    d["Active Max"]  = active * 1.5
    d["Active Min"]  = active * 0.5
    idle = np.random.exponential(200000)
    d["Idle Mean"] = idle
    d["Idle Std"]  = idle * 0.3
    d["Idle Max"]  = idle * 2
    d["Idle Min"]  = idle * 0.1
    return d

def _apply_attack_pattern(row, label):
    """Distort benign features to mimic attack patterns."""
    if label == "DoS Hulk":
        row["Flow Packets/s"]      *= 50
        row["Flow Bytes/s"]        *= 30
        row["Total Fwd Packets"]   *= 20
        row["SYN Flag Count"]       = np.random.randint(5, 20)
        row["Flow Duration"]       /= 10
    elif label == "DDoS":
        row["Flow Packets/s"]     *= 100
        row["Total Fwd Packets"]  *= 50
        row["SYN Flag Count"]      = np.random.randint(10, 50)
        row["ACK Flag Count"]      = 0
        row["Flow Duration"]      /= 100
    elif label == "PortScan":
        row["SYN Flag Count"]      = 1
        row["ACK Flag Count"]      = 0
        row["RST Flag Count"]      = 1
        row["Total Fwd Packets"]   = 1
        row["Total Backward Packets"] = 0
        row["Flow Duration"]       = np.random.randint(1, 100)
    elif label == "DoS GoldenEye":
        row["Flow Packets/s"]     *= 20
        row["PSH Flag Count"]      = np.random.randint(5, 15)
        row["ACK Flag Count"]      = np.random.randint(5, 15)
    elif label in ("FTP-Patator", "SSH-Patator"):
        row["Total Fwd Packets"]  *= 3
        row["Flow Duration"]      *= 5
        row["Fwd Packet Length Mean"] *= 0.5
    elif label in ("Web Attack",):
        row["Total Fwd Packets"]  = np.random.randint(5, 20)
        row["PSH Flag Count"]     = np.random.randint(3, 10)
    elif label == "Bot":
        row["Flow Duration"]     *= 10
        row["Total Fwd Packets"] *= 2
    elif label == "Infiltration":
        row["Flow Duration"]     *= 20
        row["Bwd Packet Length Mean"] *= 3
    elif label == "Heartbleed":
        row["Total Fwd Packets"]  = 2
        row["Total Length of Fwd Packets"] = 66
    return row

def generate(n_samples=50000, output_path="data/sample_data.csv"):
    print(f"Generating {n_samples:,} synthetic samples …")
    labels = np.random.choice(
        list(ATTACK_CLASSES.keys()),
        size=n_samples,
        p=list(ATTACK_CLASSES.values())
    )
    rows = []
    for label in labels:
        row = _base_features()
        row = _apply_attack_pattern(row, label)
        row["Label"] = label
        rows.append(row)
    df = pd.DataFrame(rows, columns=FEATURES + ["Label"])
    # Clip negatives (physical impossibility)
    for col in FEATURES:
        df[col] = df[col].clip(lower=0)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Saved {len(df):,} rows → {output_path}")
    print(df["Label"].value_counts().to_string())
    return df

if __name__ == "__main__":
    generate()
