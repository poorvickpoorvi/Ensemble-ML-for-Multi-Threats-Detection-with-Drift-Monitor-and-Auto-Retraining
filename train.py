"""
CyberSentinel – ML Training Pipeline
Trains RF, GradientBoosting, SVM, KNN + Soft-Voting Ensemble.
Usage:
  python train.py                          # synthetic data
  python train.py --data-dir /path/csvs   # real CICIDS2017
  python train.py --samples 100000
"""
import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble        import (RandomForestClassifier, VotingClassifier,
                                      HistGradientBoostingClassifier)
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics         import (classification_report, accuracy_score,
                                     precision_score, recall_score, f1_score,
                                     confusion_matrix)
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (MODELS_DIR, DATA_DIR, ENSEMBLE_PATH, SCALER_PATH,
                    ENCODER_PATH, METRICS_PATH, TEST_SIZE, VAL_SIZE,
                    RANDOM_STATE, SELECTED_FEATURES)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "utils"))
from data_generator import generate_dataset


def load_cicids2017(data_dir):
    csv_files = [f for f in os.listdir(data_dir) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    print(f"Found {len(csv_files)} CSV files ...")
    frames = []
    for fname in csv_files:
        df = pd.read_csv(os.path.join(data_dir, fname), encoding="latin1", low_memory=False)
        df.columns = df.columns.str.strip()
        frames.append(df)
        print(f"  + {fname}  ({len(df):,} rows)")
    return pd.concat(frames, ignore_index=True)


def preprocess(df, feature_cols, label_col="Label"):
    keep = [c for c in feature_cols if c in df.columns] + [label_col]
    df = df[keep].copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df[label_col])
    X = df[[c for c in feature_cols if c in df.columns]].values.astype(np.float32)
    y = df["label_enc"].values
    return X, y, le


def evaluate(name, clf, X_test, y_test, le):
    y_pred = clf.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    print(f"\n  [{name}]  Acc={acc*100:.2f}%  Prec={prec*100:.2f}%  Rec={rec*100:.2f}%  F1={f1*100:.2f}%")
    return {"accuracy": round(acc,4), "precision": round(prec,4),
            "recall": round(rec,4), "f1": round(f1,4)}


def save_confusion_matrix(clf, X_test, y_test, le, path):
    y_pred = clf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    labels = le.classes_
    fig, ax = plt.subplots(figsize=(max(10,len(labels)), max(8,len(labels)-2)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Ensemble Confusion Matrix", fontsize=14)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved confusion matrix -> {path}")


def train(data_dir=None, n_samples=50000):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR,   exist_ok=True)

    print("\n" + "="*55)
    print("  CYBERSENTINEL – Training Pipeline")
    print("="*55)

    if data_dir and os.path.isdir(data_dir):
        print(f"\n[1/6] Loading CICIDS2017 from: {data_dir}")
        df = load_cicids2017(data_dir)
        label_col = "Label"
        if label_col not in df.columns:
            candidates = [c for c in df.columns if "label" in c.lower()]
            label_col = candidates[0] if candidates else df.columns[-1]
        feat_cols = [c for c in SELECTED_FEATURES if c in df.columns]
        if len(feat_cols) < 5:
            feat_cols = [c for c in df.columns if c != label_col][:20]
    else:
        print(f"\n[1/6] Generating synthetic data ({n_samples:,} samples) ...")
        df = generate_dataset(n_samples, seed=RANDOM_STATE)
        label_col = "Label"
        feat_cols = SELECTED_FEATURES

    print(f"  Shape: {df.shape}")
    print(df[label_col].value_counts().to_string())

    print("\n[2/6] Preprocessing ...")
    X, y, le = preprocess(df, feat_cols, label_col)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X_scaled, y, test_size=TEST_SIZE + VAL_SIZE,
        random_state=RANDOM_STATE, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_tmp)
    print(f"  Train={len(X_train):,}  Val={len(X_val):,}  Test={len(X_test):,}")
    print(f"  Classes: {list(le.classes_)}")

    print("\n[3/6] Training base models ...")
    t0 = time.time()

    rf = RandomForestClassifier(
        n_estimators=100, n_jobs=-1,
        random_state=RANDOM_STATE, class_weight="balanced")

    # HistGradientBoosting as XGBoost equivalent (faster, no xgboost dependency)
    xgb = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.1, max_depth=6,
        random_state=RANDOM_STATE)

    svm = SVC(kernel="rbf", C=1.0, gamma="scale",
               probability=True, random_state=RANDOM_STATE)

    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)

    base_models = [("rf", rf), ("xgb", xgb), ("svm", svm), ("knn", knn)]
    all_metrics = {}

    for name, clf in base_models:
        print(f"  Training {name.upper()} ...", end=" ", flush=True)
        t = time.time()
        clf.fit(X_train, y_train)
        print(f"done ({time.time()-t:.1f}s)", end="")
        all_metrics[name] = evaluate(name.upper(), clf, X_test, y_test, le)

    print("\n[4/6] Building Soft-Voting Ensemble ...")
    ensemble = VotingClassifier(estimators=base_models, voting="soft", n_jobs=-1)
    ensemble.fit(X_train, y_train)
    ens_metrics = evaluate("ENSEMBLE", ensemble, X_test, y_test, le)
    all_metrics["ensemble"] = ens_metrics

    y_pred = ensemble.predict(X_test)
    print("\n  Per-class report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    print("\n[5/6] Saving artifacts ...")
    joblib.dump(ensemble, ENSEMBLE_PATH)
    joblib.dump(scaler,   SCALER_PATH)
    joblib.dump(le,       ENCODER_PATH)

    metrics_out = {
        "models":        all_metrics,
        "feature_cols":  feat_cols,
        "classes":       list(le.classes_),
        "train_samples": int(len(X_train)),
        "test_samples":  int(len(X_test)),
        "trained_at":    time.strftime("%Y-%m-%d %H:%M:%S"),
        "drift_status":  "STABLE",
        "retrain_count": 0,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)

    cm_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
    save_confusion_matrix(ensemble, X_test, y_test, le, cm_path)

    print(f"\n[6/6] Done in {time.time()-t0:.1f}s")
    print("="*55)
    print(f"  Ensemble Accuracy : {ens_metrics['accuracy']*100:.2f}%")
    print(f"  Ensemble F1-Score : {ens_metrics['f1']*100:.2f}%")
    print("="*55 + "\n")
    return ensemble, scaler, le, all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--samples",  type=int, default=50000)
    args = parser.parse_args()
    train(data_dir=args.data_dir, n_samples=args.samples)
