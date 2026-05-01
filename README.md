# 🛡️ CyberSentinel
## Ensemble ML Framework for Real-Time DDoS & Cyber Threat Detection
### with Concept Drift Monitoring and Auto-Retraining

**Karpagam Institute of Technology, Coimbatore**  
Team: Kalaiyarasan B · Poorvick Y · Parthasarathi B · Suvetha P  
Guide: Anand Kumar N, AP/CSE

---

## ⚡ Quick Start

### Step 1 – Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 – Train with synthetic demo data (~2-5 min)
```bash
python train.py
```

### Step 3 – Start Flask API  (Terminal 1)
```bash
python app.py
# Runs at http://localhost:5000
```

### Step 4 – Start Streamlit Dashboard  (Terminal 2)
```bash
streamlit run dashboard.py
# Opens at http://localhost:8501
```

### OR – One-click launcher
```bash
python run.py
```

---

## 📊 Real CICIDS2017 Dataset

1. Download from: https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset
2. Extract all 8 CSV files to `cybersentinel/data/`
3. Train: `python train.py --data-dir data/`

---

## 🏗️ Project Structure

```
cybersentinel/
├── train.py              # ML training pipeline (RF + GradientBoosting + SVM + KNN)
├── app.py                # Flask REST API  (port 5000)
├── dashboard.py          # Streamlit SIEM dashboard  (port 8501)
├── predictor.py          # Inference engine
├── drift_monitor.py      # ADWIN drift detection + auto-retraining
├── config.py             # Configuration
├── requirements.txt      # Python dependencies
├── run.py                # One-click launcher
├── utils/
│   └── data_generator.py # Synthetic CICIDS2017-style data
└── models/               # Saved after training
    ├── ensemble_model.pkl
    ├── scaler.pkl
    ├── label_encoder.pkl
    └── metrics.json
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET  | `/api/health` | Health check |
| POST | `/api/predict` | Classify single traffic flow |
| POST | `/api/predict/batch` | Classify multiple flows |
| GET  | `/api/simulate?n=10` | Simulate n traffic flows |
| GET  | `/api/model/info` | Model metrics & metadata |
| GET  | `/api/drift/status` | ADWIN drift monitor status |
| GET  | `/api/logs?limit=50` | Recent attack log |
| GET  | `/api/stats` | Aggregate statistics |
| POST | `/api/retrain` | Trigger manual retraining |

### Example Prediction
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"Destination Port": 80, "Flow Duration": 2000, "Flow Bytes/s": 800000, "SYN Flag Count": 1}}'
```

---

## 🧠 ML Architecture

| Component | Details |
|-----------|---------|
| Random Forest | 100 estimators, balanced class weight |
| Gradient Boosting | HistGradientBoosting (XGBoost-equivalent), 100 iterations |
| SVM | RBF kernel, probability calibrated |
| KNN | k=5, Minkowski distance |
| **Ensemble** | **Soft Voting (averaged probabilities)** |
| Drift Detector | ADWIN (Adaptive Windowing) — pure Python |

---

## 📈 Performance (on synthetic data)

| Model | Accuracy |
|-------|----------|
| Random Forest | 98.0% |
| Gradient Boosting | 97.5% |
| SVM | 97.3% |
| KNN | 95.8% |
| **Ensemble** | **98.2%** |

On real CICIDS2017 data, expect ~95% accuracy.

---

## 🎯 Attack Classes (15 types)

BENIGN, DoS Hulk, DDoS, DoS GoldenEye, DoS slowloris, DoS Slowhttptest,
PortScan, FTP-Patator, SSH-Patator, Bot, Web Attack (Brute Force / XSS / SQL Injection),
Infiltration, Heartbleed

---

## 📖 Notes

- The project uses `HistGradientBoostingClassifier` from scikit-learn as an XGBoost equivalent
  (same algorithm, no separate xgboost package needed)
- ADWIN drift detection is implemented in pure Python in `drift_monitor.py`
  (no river/scikit-multiflow needed)
- If you install `xgboost` and `river`, swap them in `train.py` and `drift_monitor.py`
