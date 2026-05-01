"""
CyberSentinel Configuration
"""
import os

# Paths
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")
MODELS_DIR    = os.path.join(BASE_DIR, "models")

# Model filenames
ENSEMBLE_PATH  = os.path.join(MODELS_DIR, "ensemble_model.pkl")
SCALER_PATH    = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODER_PATH   = os.path.join(MODELS_DIR, "label_encoder.pkl")
METRICS_PATH   = os.path.join(MODELS_DIR, "metrics.json")

# Training
TEST_SIZE       = 0.15
VAL_SIZE        = 0.15
RANDOM_STATE    = 42
RETRAIN_THRESHOLD = 0.90   # accuracy below this triggers retraining
DRIFT_WARNING     = 0.92   # accuracy below this triggers warning

# Flask API
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = False

# Streamlit dashboard
DASHBOARD_PORT = 8501
API_BASE_URL   = "http://localhost:5000"

# Attack classes (CICIDS2017)
ATTACK_CLASSES = [
    "BENIGN",
    "DoS Hulk",
    "PortScan",
    "DDoS",
    "DoS GoldenEye",
    "FTP-Patator",
    "SSH-Patator",
    "DoS slowloris",
    "DoS Slowhttptest",
    "Bot",
    "Web Attack – Brute Force",
    "Web Attack – XSS",
    "Web Attack – Sql Injection",
    "Infiltration",
    "Heartbleed",
]

SEVERITY_MAP = {
    "BENIGN":                    "NONE",
    "Bot":                       "MEDIUM",
    "FTP-Patator":               "HIGH",
    "SSH-Patator":               "HIGH",
    "DoS slowloris":             "HIGH",
    "DoS Slowhttptest":          "HIGH",
    "DoS Hulk":                  "CRITICAL",
    "DoS GoldenEye":             "CRITICAL",
    "DDoS":                      "CRITICAL",
    "PortScan":                  "HIGH",
    "Web Attack – Brute Force":  "HIGH",
    "Web Attack – XSS":          "HIGH",
    "Web Attack – Sql Injection":"CRITICAL",
    "Infiltration":              "CRITICAL",
    "Heartbleed":                "CRITICAL",
}

# 20 key features selected for demo / real-time mode
SELECTED_FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Max",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "Fwd PSH Flags",
    "SYN Flag Count",
    "ACK Flag Count",
]
