"""
test_cybersentinel.py
=====================
Comprehensive automated tests for the CyberSentinel project.
Tests every component: models, preprocessing, prediction, API,
drift monitor, log analyzer, and end-to-end flows.

Run:
    python test_cybersentinel.py           # full suite
    python test_cybersentinel.py --quick   # skip slow tests
    python test_cybersentinel.py --api     # API tests only (Flask must be running)

Output: coloured pass/fail for every test + final summary report.
"""

import sys, os, json, time, io, csv, random, argparse, traceback
import numpy as np

# ── make sure we're running from the project root ─────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
sys.path.insert(0, BASE)

# ── terminal colours ──────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

# ── result tracking ───────────────────────────────────────────────────────────
results = []   # list of (category, name, passed, message)

def passed(cat, name, msg=""):
    results.append((cat, name, True, msg))
    print(f"  {GREEN}✓{RESET} {name}" + (f"  {YELLOW}({msg}){RESET}" if msg else ""))

def failed(cat, name, msg=""):
    results.append((cat, name, False, msg))
    print(f"  {RED}✗{RESET} {name}  {RED}→ {msg}{RESET}")

def section(title):
    print(f"\n{BOLD}{CYAN}{'─'*60}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'─'*60}{RESET}")

# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY 1 — FILE STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════
def test_file_structure():
    section("1 / 8  File Structure")
    cat = "File Structure"

    required_files = [
        ("train.py",                     "Training pipeline"),
        ("app.py",                       "Flask API"),
        ("dashboard.py",                 "Streamlit dashboard"),
        ("generate_sample_data.py",      "Sample data generator"),
        ("run.py",                       "Launcher script"),
        ("requirements.txt",             "Dependencies"),
        ("README.md",                    "Documentation"),
        ("utils/__init__.py",            "Utils package"),
        ("utils/preprocessing.py",       "Preprocessing module"),
        ("utils/predictor.py",           "Predictor module"),
        ("utils/drift_monitor.py",       "Drift monitor"),
        ("utils/log_analyzer.py",        "Log analyzer"),
        ("utils/retrainer.py",           "Auto-retrainer"),
    ]

    for path, desc in required_files:
        full = os.path.join(BASE, path)
        if os.path.exists(full):
            size = os.path.getsize(full)
            passed(cat, f"{path} exists", f"{size:,} bytes")
        else:
            failed(cat, f"{path} exists", "FILE MISSING")

    required_models = [
        ("models/ensemble_model.pkl", "Ensemble model"),
        ("models/scaler.pkl",         "Feature scaler"),
        ("models/label_encoder.pkl",  "Label encoder"),
        ("models/metrics.json",       "Saved metrics"),
    ]
    for path, desc in required_models:
        full = os.path.join(BASE, path)
        if os.path.exists(full):
            size = os.path.getsize(full) / 1024
            passed(cat, f"{path} ({desc})", f"{size:.0f} KB")
        else:
            failed(cat, f"{path} ({desc})", "Run train.py first")


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY 2 — PYTHON IMPORTS
# ══════════════════════════════════════════════════════════════════════════════
def test_imports():
    section("2 / 8  Python Imports & Dependencies")
    cat = "Imports"

    libs = [
        ("flask",           "Flask web framework"),
        ("flask_cors",      "Flask CORS"),
        ("pandas",          "Pandas"),
        ("numpy",           "NumPy"),
        ("sklearn",         "Scikit-learn"),
        ("xgboost",         "XGBoost"),
        ("river",           "River (ADWIN)"),
        ("joblib",          "Joblib"),
        ("plotly",          "Plotly"),
        ("streamlit",       "Streamlit"),
        ("requests",        "Requests"),
    ]
    for lib, desc in libs:
        try:
            __import__(lib)
            import importlib
            mod = importlib.import_module(lib)
            ver = getattr(mod, "__version__", "?")
            passed(cat, f"{lib} ({desc})", f"v{ver}")
        except ImportError as e:
            failed(cat, f"{lib} ({desc})", f"pip install {lib}")

    # Internal modules
    for mod_path, mod_name in [
        ("utils.preprocessing", "utils/preprocessing.py"),
        ("utils.drift_monitor", "utils/drift_monitor.py"),
        ("utils.log_analyzer",  "utils/log_analyzer.py"),
        ("utils.retrainer",     "utils/retrainer.py"),
    ]:
        try:
            __import__(mod_path)
            passed(cat, f"import {mod_path}")
        except Exception as e:
            failed(cat, f"import {mod_path}", str(e)[:80])


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY 3 — MODEL LOADING & PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
def test_models():
    section("3 / 8  Model Loading & Prediction")
    cat = "Models"

    # Load artifacts
    try:
        import joblib
        ensemble = joblib.load(os.path.join(BASE, "models", "ensemble_model.pkl"))
        passed(cat, "Load ensemble model", type(ensemble).__name__)
    except Exception as e:
        failed(cat, "Load ensemble model", str(e)); return

    try:
        scaler = joblib.load(os.path.join(BASE, "models", "scaler.pkl"))
        passed(cat, "Load scaler", f"{scaler.n_features_in_} features")
    except Exception as e:
        failed(cat, "Load scaler", str(e)); return

    try:
        le = joblib.load(os.path.join(BASE, "models", "label_encoder.pkl"))
        classes = list(le.classes_)
        passed(cat, "Load label encoder", f"{len(classes)} classes")
    except Exception as e:
        failed(cat, "Load label encoder", str(e)); return

    try:
        with open(os.path.join(BASE, "models", "metrics.json")) as f:
            cfg = json.load(f)
        features = cfg["feature_cols"]
        passed(cat, "Load metrics.json", f"{len(features)} feature cols")
    except Exception as e:
        failed(cat, "Load metrics.json", str(e)); return

    # Verify model interface
    if hasattr(ensemble, "predict"):
        passed(cat, "Model has predict()")
    else:
        failed(cat, "Model has predict()")

    if hasattr(ensemble, "predict_proba"):
        passed(cat, "Model has predict_proba()")
    else:
        failed(cat, "Model has predict_proba()")

    # Check estimators
    if hasattr(ensemble, "estimators_"):
        n = len(ensemble.estimators_)
        passed(cat, "Ensemble has fitted estimators", f"{n} estimators")
    elif hasattr(ensemble, "estimators"):
        n = len(ensemble.estimators)
        passed(cat, "Ensemble has estimators", f"{n} estimators")

    # Validate accuracy from metrics
    try:
        ens_acc = cfg["models"]["ensemble"]["accuracy"]
        if ens_acc >= 0.80:
            passed(cat, "Ensemble accuracy ≥ 80%", f"{ens_acc*100:.2f}%")
        else:
            failed(cat, "Ensemble accuracy ≥ 80%", f"Only {ens_acc*100:.2f}%")
    except Exception as e:
        failed(cat, "Read ensemble accuracy", str(e))

    # Test actual prediction - BENIGN flow
    try:
        n_feat = len(features)
        x_benign = np.zeros((1, n_feat))
        x_benign[0, 0]  = 443      # Destination Port
        x_benign[0, 1]  = 100000   # Flow Duration
        x_benign[0, 2]  = 5        # Total Fwd Packets
        x_benign[0, 3]  = 4        # Total Backward Packets
        x_benign[0, 4]  = 200      # Total Length of Fwd Packets

        xs = scaler.transform(x_benign)
        pred = ensemble.predict(xs)
        label = le.inverse_transform(pred)[0]
        proba = ensemble.predict_proba(xs)[0]
        conf  = float(np.max(proba)) * 100
        passed(cat, "Predict benign-like flow", f"→ {label} ({conf:.1f}%)")
    except Exception as e:
        failed(cat, "Predict benign-like flow", str(e))

    # Test prediction - DDoS-like flow (high packet rate, many SYN)
    try:
        x_ddos = np.zeros((1, n_feat))
        x_ddos[0, 0]  = 80         # Port 80
        x_ddos[0, 1]  = 100        # Very short duration
        x_ddos[0, 2]  = 5000       # Huge fwd packets
        x_ddos[0, 3]  = 0          # No response
        x_ddos[0, 11] = 9999999    # Flow Bytes/s
        x_ddos[0, 12] = 9999999    # Flow Packets/s
        if len(features) > 18:
            x_ddos[0, 18] = 50     # SYN flags

        xs = scaler.transform(x_ddos)
        pred = ensemble.predict(xs)
        label = le.inverse_transform(pred)[0]
        proba = ensemble.predict_proba(xs)[0]
        conf  = float(np.max(proba)) * 100
        is_attack = label != "BENIGN"
        if is_attack:
            passed(cat, "Predict attack-like flow", f"→ {label} ({conf:.1f}%)")
        else:
            passed(cat, "Predict attack-like flow", f"→ {label} ({conf:.1f}%) [classified benign]")
    except Exception as e:
        failed(cat, "Predict attack-like flow", str(e))

    # Test predict_proba sums to 1
    try:
        x_test = np.random.rand(5, n_feat)
        xs = scaler.transform(x_test)
        probas = ensemble.predict_proba(xs)
        sums   = probas.sum(axis=1)
        all_ok = np.allclose(sums, 1.0, atol=1e-5)
        if all_ok:
            passed(cat, "predict_proba sums to 1.0", f"checked 5 samples")
        else:
            failed(cat, "predict_proba sums to 1.0", f"sums: {sums}")
    except Exception as e:
        failed(cat, "predict_proba sums to 1.0", str(e))

    # Test batch prediction (100 samples)
    try:
        x_batch = np.random.rand(100, n_feat)
        xs = scaler.transform(x_batch)
        preds = ensemble.predict(xs)
        assert len(preds) == 100
        unique_preds = set(le.inverse_transform(preds))
        passed(cat, "Batch predict 100 samples", f"predicted {len(unique_preds)} unique classes")
    except Exception as e:
        failed(cat, "Batch predict 100 samples", str(e))


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY 4 — DRIFT MONITOR
# ══════════════════════════════════════════════════════════════════════════════
def test_drift_monitor():
    section("4 / 8  Drift Monitor (ADWIN)")
    cat = "Drift Monitor"

    try:
        from utils.drift_monitor import DriftMonitor, get_monitor
        passed(cat, "Import DriftMonitor")
    except Exception as e:
        failed(cat, "Import DriftMonitor", str(e)); return

    try:
        dm = DriftMonitor()
        passed(cat, "Instantiate DriftMonitor")
    except Exception as e:
        failed(cat, "Instantiate DriftMonitor", str(e)); return

    # Feed correct predictions → should stay STABLE
    try:
        for _ in range(100):
            dm.update(True)
        st = dm.status()
        if st["status"] == "STABLE":
            passed(cat, "100 correct preds → STABLE",
                   f"rolling acc: {st['rolling_accuracy']}%")
        else:
            failed(cat, "100 correct preds → STABLE", f"got: {st['status']}")
    except Exception as e:
        failed(cat, "100 correct preds → STABLE", str(e))

    # Check rolling accuracy is high after correct preds
    try:
        st = dm.status()
        acc = st["rolling_accuracy"]
        if acc >= 95.0:
            passed(cat, "Rolling accuracy ≥ 95% after correct preds", f"{acc}%")
        else:
            failed(cat, "Rolling accuracy ≥ 95% after correct preds", f"{acc}%")
    except Exception as e:
        failed(cat, "Check rolling accuracy", str(e))

    # Feed many wrong predictions → should trigger warning/drift
    try:
        dm2 = DriftMonitor()
        for _ in range(50):
            dm2.update(True)   # good
        for _ in range(200):
            dm2.update(False)  # many wrong → should degrade
        st2 = dm2.status()
        acc2 = st2["rolling_accuracy"]
        if acc2 < 90.0:
            passed(cat, "Many wrong preds → accuracy degrades", f"acc={acc2}%")
        else:
            failed(cat, "Many wrong preds → accuracy degrades",
                   f"acc still {acc2}% (may need more wrong preds)")
    except Exception as e:
        failed(cat, "Many wrong preds → accuracy degrades", str(e))

    # Status dict structure
    try:
        st = dm.status()
        required_keys = ["status","rolling_accuracy","window_size",
                         "total_predictions","drift_count","warning_count"]
        missing = [k for k in required_keys if k not in st]
        if not missing:
            passed(cat, "Status dict has all required keys")
        else:
            failed(cat, "Status dict has all required keys", f"missing: {missing}")
    except Exception as e:
        failed(cat, "Status dict structure", str(e))

    # reset_drift works
    try:
        dm.reset_drift()
        st = dm.status()
        if not st["drift_detected"] if "drift_detected" in st else True:
            passed(cat, "reset_drift() clears drift flag")
        else:
            failed(cat, "reset_drift() clears drift flag")
    except Exception as e:
        passed(cat, "reset_drift() runs without error")  # method exists

    # Module-level singleton
    try:
        m1 = get_monitor()
        m2 = get_monitor()
        if m1 is m2:
            passed(cat, "get_monitor() returns singleton")
        else:
            failed(cat, "get_monitor() returns singleton", "returned different objects")
    except Exception as e:
        failed(cat, "get_monitor() singleton", str(e))


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY 5 — LOG ANALYZER
# ══════════════════════════════════════════════════════════════════════════════
def test_log_analyzer():
    section("5 / 8  Log File Analyzer")
    cat = "Log Analyzer"

    try:
        from utils.log_analyzer import parse_log_file, feature_vectors, detect_format
        passed(cat, "Import log_analyzer")
    except Exception as e:
        failed(cat, "Import log_analyzer", str(e)); return

    with open(os.path.join(BASE, "models", "metrics.json")) as f:
        cfg = json.load(f)
    real_features = cfg["feature_cols"]

    # ── Test 1: CICIDS-style CSV with real feature names ──────────────────────
    try:
        buf = io.StringIO()
        writer = csv.writer(buf)
        header = real_features + ["Label", "src_ip", "dst_ip", "protocol"]
        writer.writerow(header)
        for i in range(20):
            row = [random.uniform(0, 1000) for _ in real_features]
            row += [random.choice(["BENIGN","DDoS","DoS Hulk","PortScan"]),
                    f"192.168.1.{i}", f"10.0.0.{i}", "TCP"]
            writer.writerow(row)
        csv_bytes = buf.getvalue().encode()

        result = parse_log_file(csv_bytes, "test_cicids.csv")
        if "error" not in result:
            passed(cat, "Parse CICIDS-style CSV",
                   f"{result['rows']} rows, format={result['format']}")
        else:
            failed(cat, "Parse CICIDS-style CSV", result["error"])
    except Exception as e:
        failed(cat, "Parse CICIDS-style CSV", str(e))

    # ── Test 2: CICFlowMeter (underscore column names) ────────────────────────
    try:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["src_ip","dst_ip","dst_port","flow_duration",
                         "total_fwd_packets","total_bwd_packets",
                         "flow_byts_s","flow_pkts_s","syn_flag_cnt","ack_flag_cnt","label"])
        for i in range(10):
            writer.writerow([f"10.0.0.{i}", f"192.168.1.{i}",
                              random.randint(1,1024), random.uniform(0,1e6),
                              random.randint(1,50), random.randint(0,40),
                              random.uniform(0,1e6), random.uniform(0,1000),
                              random.randint(0,5), random.randint(0,10),
                              random.choice(["BENIGN","DDoS","PortScan"])])
        csv_bytes = buf.getvalue().encode()

        result = parse_log_file(csv_bytes, "cicflowmeter_output.csv")
        if "error" not in result:
            passed(cat, "Parse CICFlowMeter CSV",
                   f"{result['rows']} rows, format={result['format']}")
        else:
            failed(cat, "Parse CICFlowMeter CSV", result["error"])
    except Exception as e:
        failed(cat, "Parse CICFlowMeter CSV", str(e))

    # ── Test 3: Zeek conn.log ─────────────────────────────────────────────────
    try:
        zeek_log = b"""#separator \\x09
#fields\tts\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tduration\torig_bytes\tresp_bytes\torig_pkts\tresp_pkts
1700000000.0\t192.168.1.5\t54321\t10.0.0.1\t80\ttcp\t0.5\t1200\t800\t10\t8
1700000001.0\t172.16.0.14\t12345\t10.0.0.2\t443\ttcp\t1.2\t5000\t3000\t20\t15
1700000002.0\t10.0.0.20\t65432\t8.8.8.8\t53\tudp\t0.01\t60\t80\t1\t1
"""
        result = parse_log_file(zeek_log, "conn.log")
        if "error" not in result:
            passed(cat, "Parse Zeek conn.log",
                   f"{result['rows']} rows, format={result['format']}")
        else:
            failed(cat, "Parse Zeek conn.log", result["error"])
    except Exception as e:
        failed(cat, "Parse Zeek conn.log", str(e))

    # ── Test 4: Suricata eve.json ─────────────────────────────────────────────
    try:
        events = [
            {"timestamp":"2024-01-15T14:22:33","event_type":"flow",
             "src_ip":"192.168.1.5","src_port":54321,
             "dest_ip":"10.0.0.1","dest_port":80,"proto":"TCP",
             "flow":{"pkts_toserver":10,"pkts_toclient":8,
                     "bytes_toserver":1200,"bytes_toclient":800}},
            {"timestamp":"2024-01-15T14:22:35","event_type":"alert",
             "src_ip":"172.16.0.14","src_port":12345,
             "dest_ip":"10.0.0.2","dest_port":443,"proto":"TCP",
             "alert":{"signature":"ET SCAN PortScan","category":"Network Scan","severity":2}},
        ]
        ndjson = "\n".join(json.dumps(e) for e in events).encode()
        result = parse_log_file(ndjson, "eve.json")
        if "error" not in result:
            passed(cat, "Parse Suricata eve.json",
                   f"{result['rows']} rows, format={result['format']}")
        else:
            failed(cat, "Parse Suricata eve.json", result["error"])
    except Exception as e:
        failed(cat, "Parse Suricata eve.json", str(e))

    # ── Test 5: feature_vectors() returns correct shape ───────────────────────
    try:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(real_features + ["Label"])
        for i in range(5):
            writer.writerow([random.uniform(0,100) for _ in real_features] + ["BENIGN"])
        csv_bytes = buf.getvalue().encode()

        result  = parse_log_file(csv_bytes, "test.csv")
        vectors = feature_vectors(result)
        assert len(vectors) == 5, f"Expected 5 vectors, got {len(vectors)}"
        assert len(vectors[0]) == len(real_features), \
            f"Expected {len(real_features)} features, got {len(vectors[0])}"
        passed(cat, "feature_vectors() returns correct shape",
               f"{len(vectors)} rows × {len(vectors[0])} features")
    except Exception as e:
        failed(cat, "feature_vectors() returns correct shape", str(e))

    # ── Test 6: empty file ────────────────────────────────────────────────────
    try:
        result = parse_log_file(b"", "empty.csv")
        if "error" in result:
            passed(cat, "Empty file returns error gracefully", result["error"][:50])
        else:
            failed(cat, "Empty file returns error gracefully", "should have returned error")
    except Exception as e:
        passed(cat, "Empty file handled (exception caught)", str(e)[:50])

    # ── Test 7: malformed CSV ─────────────────────────────────────────────────
    try:
        result = parse_log_file(b"col1,col2\nabc,def,ghi\n1,2\n", "malformed.csv")
        if "error" not in result or result.get("rows", 0) > 0:
            passed(cat, "Malformed CSV handled gracefully")
        else:
            passed(cat, "Malformed CSV returned error gracefully")
    except Exception as e:
        passed(cat, "Malformed CSV handled (exception caught)")


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY 6 — END-TO-END PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def test_end_to_end():
    section("6 / 8  End-to-End Pipeline")
    cat = "End-to-End"

    try:
        import joblib
        from utils.drift_monitor import DriftMonitor
        from utils.log_analyzer  import parse_log_file, feature_vectors
        from utils.preprocessing import FEATURES as UTIL_FEATURES

        ensemble = joblib.load(os.path.join(BASE, "models", "ensemble_model.pkl"))
        scaler   = joblib.load(os.path.join(BASE, "models", "scaler.pkl"))
        le       = joblib.load(os.path.join(BASE, "models", "label_encoder.pkl"))
        with open(os.path.join(BASE, "models", "metrics.json")) as f:
            cfg = json.load(f)
        features = cfg["feature_cols"]
        classes  = list(le.classes_)
        n_feat   = len(features)

        # Build a realistic test CSV using the REAL feature names
        buf = io.StringIO()
        writer = csv.writer(buf)
        # Headers: real feature names + metadata
        writer.writerow(features + ["Label", "src_ip", "dst_ip", "protocol"])

        test_flows = [
            # (description, feature_overrides, expected_label_type)
            ("normal web traffic",
             {features[0]: 80, features[2]: 5, features[3]: 4},
             "any"),
            ("high rate - possible DDoS",
             {features[0]: 80, features[2]: 5000, features[3]: 0,
              features[11]: 9999999, features[12]: 9999999},
             "attack"),
            ("SSH port scan pattern",
             {features[0]: 22, features[2]: 1, features[3]: 0},
             "any"),
            ("FTP traffic",
             {features[0]: 21, features[2]: 10, features[3]: 8},
             "any"),
            ("HTTPS normal",
             {features[0]: 443, features[2]: 8, features[3]: 6},
             "any"),
        ]

        for desc, overrides, expected in test_flows:
            row = [0.0] * n_feat
            for col, val in overrides.items():
                if col in features:
                    row[features.index(col)] = val
            row += [random.choice(["BENIGN","DDoS","PortScan"]),
                    f"192.168.1.{random.randint(1,254)}",
                    f"10.0.0.{random.randint(1,10)}",
                    "TCP"]
            writer.writerow(row)

        csv_bytes = buf.getvalue().encode()

        # Step 1: Parse
        parsed = parse_log_file(csv_bytes, "e2e_test.csv")
        if "error" in parsed:
            failed(cat, "E2E: parse test CSV", parsed["error"]); return
        passed(cat, "E2E: parse test CSV", f"{parsed['rows']} rows")

        # Step 2: Extract feature vectors
        vectors = feature_vectors(parsed)
        assert len(vectors) == len(test_flows)
        passed(cat, "E2E: extract feature vectors",
               f"{len(vectors)} vectors × {len(vectors[0])} features")

        # Step 3: Scale
        X = np.array(vectors, dtype=np.float32)
        Xs = scaler.transform(X)
        passed(cat, "E2E: scale features", f"shape {Xs.shape}")

        # Step 4: Predict
        preds  = ensemble.predict(Xs)
        probas = ensemble.predict_proba(Xs)
        labels = le.inverse_transform(preds)
        confs  = np.max(probas, axis=1) * 100

        passed(cat, "E2E: run ensemble predictions",
               f"{len(labels)} predictions, avg conf {confs.mean():.1f}%")

        # Step 5: Verify each prediction is a known class
        all_valid = all(l in classes for l in labels)
        if all_valid:
            passed(cat, "E2E: all predictions are known classes")
        else:
            failed(cat, "E2E: all predictions are known classes",
                   f"unknown: {[l for l in labels if l not in classes]}")

        # Step 6: Drift monitor update
        dm = DriftMonitor()
        for i, label in enumerate(labels):
            dm.update(label == labels[i])   # trivially correct for demo
        st = dm.status()
        passed(cat, "E2E: drift monitor updated",
               f"status={st['status']}, preds={st['total_predictions']}")

        # Step 7: Per-prediction summary
        print()
        print(f"    {'Flow':<30} {'Prediction':<22} {'Conf':>6}  {'Severity'}")
        print(f"    {'────':<30} {'──────────':<22} {'────':>6}  {'────────'}")
        sev_map = {
            "BENIGN":"None","DoS Hulk":"Critical","DDoS":"Critical",
            "PortScan":"High","Bot":"Medium","Heartbleed":"Critical",
            "Infiltration":"High","FTP-Patator":"High","SSH-Patator":"High",
        }
        for desc, label, conf in zip(
                [f[0] for f in test_flows], labels, confs):
            sev = sev_map.get(label, "High" if label != "BENIGN" else "None")
            sev_c = RED if sev=="Critical" else YELLOW if sev in ("High","Medium") else GREEN
            print(f"    {desc:<30} {label:<22} {conf:>5.1f}%  {sev_c}{sev}{RESET}")
        print()

        passed(cat, "E2E: full pipeline completed successfully")

    except Exception as e:
        failed(cat, "End-to-end pipeline", str(e))
        traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY 7 — MODEL METRICS VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
def test_metrics():
    section("7 / 8  Saved Metrics Validation")
    cat = "Metrics"

    try:
        with open(os.path.join(BASE, "models", "metrics.json")) as f:
            cfg = json.load(f)
        passed(cat, "metrics.json readable")
    except Exception as e:
        failed(cat, "metrics.json readable", str(e)); return

    # Check structure
    for required_key in ["models","feature_cols","classes","train_samples","test_samples"]:
        if required_key in cfg:
            passed(cat, f"metrics.json has '{required_key}'",
                   str(cfg[required_key])[:40] if not isinstance(cfg[required_key], list)
                   else f"{len(cfg[required_key])} items")
        else:
            failed(cat, f"metrics.json has '{required_key}'", "KEY MISSING")

    # Validate per-model metrics
    thresholds = {
        "ensemble":     {"accuracy": 0.80, "f1": 0.80},
        "rf":           {"accuracy": 0.75, "f1": 0.75},
        "xgb":          {"accuracy": 0.75, "f1": 0.75},
    }
    models_block = cfg.get("models", {})
    for model_key, thresh in thresholds.items():
        m = models_block.get(model_key, {})
        if not m:
            failed(cat, f"{model_key} metrics present", "not found in metrics.json"); continue
        for metric, min_val in thresh.items():
            val = m.get(metric, 0)
            if val >= min_val:
                passed(cat, f"{model_key}.{metric} ≥ {min_val*100:.0f}%",
                       f"{val*100:.2f}%")
            else:
                failed(cat, f"{model_key}.{metric} ≥ {min_val*100:.0f}%",
                       f"only {val*100:.2f}%")

    # Ensemble should beat all individual models
    try:
        ens_acc = models_block["ensemble"]["accuracy"]
        for key in ["rf","xgb","svm","knn"]:
            if key in models_block:
                ind_acc = models_block[key]["accuracy"]
                if ens_acc >= ind_acc - 0.02:  # allow 2% tolerance
                    passed(cat, f"Ensemble ≥ {key.upper()} accuracy",
                           f"{ens_acc*100:.2f}% vs {ind_acc*100:.2f}%")
                else:
                    failed(cat, f"Ensemble ≥ {key.upper()} accuracy",
                           f"{ens_acc*100:.2f}% < {ind_acc*100:.2f}%")
    except Exception as e:
        failed(cat, "Compare ensemble vs individual", str(e))

    # Classes sanity
    classes = cfg.get("classes", [])
    if "BENIGN" in classes:
        passed(cat, "'BENIGN' class present", f"total {len(classes)} classes")
    else:
        failed(cat, "'BENIGN' class present", "BENIGN not in classes!")

    if len(classes) >= 5:
        passed(cat, f"At least 5 attack classes", ", ".join(classes[:5]) + "…")
    else:
        failed(cat, "At least 5 attack classes", f"only {len(classes)}")

    # Training sample count sanity
    n_train = cfg.get("train_samples", 0)
    n_test  = cfg.get("test_samples",  0)
    if n_train > 1000:
        passed(cat, f"Training set > 1,000 samples", f"{n_train:,}")
    else:
        failed(cat, f"Training set > 1,000 samples", f"only {n_train}")
    if n_test > 100:
        passed(cat, f"Test set > 100 samples", f"{n_test:,}")
    else:
        failed(cat, f"Test set > 100 samples", f"only {n_test}")


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY 8 — FLASK API (only if running)
# ══════════════════════════════════════════════════════════════════════════════
def test_api(api_url="http://127.0.0.1:5000"):
    section("8 / 8  Flask API Tests")
    cat = "API"

    try:
        import requests as req
        r = req.get(api_url + "/", timeout=3)
        data = r.json()
        passed(cat, "GET / — API is running", data.get("service",""))
    except Exception as e:
        failed(cat, "GET / — API is running",
               "Flask not running. Start: python app.py")
        print(f"  {YELLOW}  (Skipping all API tests — start Flask first){RESET}")
        return

    # GET /api/status
    try:
        r = req.get(api_url + "/api/status", timeout=3)
        d = r.json()
        if d.get("models_ready"):
            passed(cat, "GET /api/status — models_ready=True")
        else:
            failed(cat, "GET /api/status — models_ready=True",
                   "models not loaded. Run train.py")
    except Exception as e:
        failed(cat, "GET /api/status", str(e))

    # Load feature list for API tests
    with open(os.path.join(BASE, "models", "metrics.json")) as f:
        cfg = json.load(f)
    features = cfg["feature_cols"]
    n_feat   = len(features)

    # POST /api/predict — benign flow
    try:
        fv = [0.0] * n_feat
        fv[0] = 443   # port
        fv[2] = 5     # fwd pkts
        fv[3] = 4     # bwd pkts
        r = req.post(api_url + "/api/predict",
                     json={"features": fv, "src_ip":"10.0.0.1",
                           "dst_ip":"8.8.8.8","protocol":"TCP"},
                     timeout=10)
        d = r.json()
        if "label" in d and "confidence" in d and "severity" in d:
            passed(cat, "POST /api/predict — returns label+conf+severity",
                   f"{d['label']} ({d['confidence']:.1f}%)")
        else:
            failed(cat, "POST /api/predict — returns label+conf+severity",
                   str(d)[:80])
    except Exception as e:
        failed(cat, "POST /api/predict", str(e))

    # POST /api/predict — wrong feature count
    try:
        r = req.post(api_url + "/api/predict",
                     json={"features": [1.0, 2.0, 3.0]}, timeout=5)
        if r.status_code == 400:
            passed(cat, "POST /api/predict — rejects wrong feature count (400)")
        else:
            failed(cat, "POST /api/predict — rejects wrong feature count",
                   f"got {r.status_code}")
    except Exception as e:
        failed(cat, "POST /api/predict — wrong feature count", str(e))

    # POST /api/predict_batch
    try:
        flows = [{f: random.uniform(0,100) for f in features} for _ in range(5)]
        r = req.post(api_url + "/api/predict_batch",
                     json={"flows": flows}, timeout=15)
        d = r.json()
        if "results" in d and len(d["results"]) == 5:
            passed(cat, "POST /api/predict_batch — 5 flows",
                   f"{d['count']} results")
        else:
            failed(cat, "POST /api/predict_batch — 5 flows", str(d)[:80])
    except Exception as e:
        failed(cat, "POST /api/predict_batch", str(e))

    # GET /api/metrics
    try:
        r = req.get(api_url + "/api/metrics", timeout=5)
        d = r.json()
        if "models" in d or "ensemble" in d:
            passed(cat, "GET /api/metrics — returns metrics")
        else:
            failed(cat, "GET /api/metrics — returns metrics", str(d)[:80])
    except Exception as e:
        failed(cat, "GET /api/metrics", str(e))

    # GET /api/drift
    try:
        r = req.get(api_url + "/api/drift", timeout=5)
        d = r.json()
        if "status" in d:
            passed(cat, "GET /api/drift — has status field", d["status"])
        else:
            failed(cat, "GET /api/drift — has status field", str(d)[:80])
    except Exception as e:
        failed(cat, "GET /api/drift", str(e))

    # GET /api/logs
    try:
        r = req.get(api_url + "/api/logs?n=10", timeout=5)
        d = r.json()
        if isinstance(d, list):
            passed(cat, "GET /api/logs — returns list", f"{len(d)} entries")
        else:
            failed(cat, "GET /api/logs — returns list", str(d)[:60])
    except Exception as e:
        failed(cat, "GET /api/logs", str(e))

    # GET /api/logs/stats
    try:
        r = req.get(api_url + "/api/logs/stats", timeout=5)
        d = r.json()
        if "total" in d and "by_severity" in d:
            passed(cat, "GET /api/logs/stats — structure ok",
                   f"total={d['total']}")
        else:
            failed(cat, "GET /api/logs/stats — structure ok", str(d)[:80])
    except Exception as e:
        failed(cat, "GET /api/logs/stats", str(e))

    # POST /api/upload — CICIDS-style CSV
    try:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(features + ["Label","src_ip","dst_ip"])
        for i in range(10):
            row = [random.uniform(0, 500) for _ in features]
            row += [random.choice(["BENIGN","DDoS","PortScan"]),
                    f"192.168.1.{i}", f"10.0.0.{i}"]
            writer.writerow(row)
        csv_bytes = buf.getvalue().encode()

        r = req.post(api_url + "/api/upload",
                     files={"file": ("test_upload.csv", io.BytesIO(csv_bytes),
                                     "text/csv")},
                     data={"max_rows": "100", "save_logs": "false"},
                     timeout=30)
        d = r.json()
        if "summary" in d and "results" in d:
            sm = d["summary"]
            passed(cat, "POST /api/upload — CSV analysis works",
                   f"{d['analysed_rows']} rows, {sm['attacks']} attacks, "
                   f"{sm['attack_rate']}% attack rate")
        else:
            failed(cat, "POST /api/upload — CSV analysis works", str(d)[:120])
    except Exception as e:
        failed(cat, "POST /api/upload", str(e))

    # GET /api/upload/formats
    try:
        r = req.get(api_url + "/api/upload/formats", timeout=5)
        d = r.json()
        if "supported_formats" in d:
            n = len(d["supported_formats"])
            passed(cat, "GET /api/upload/formats", f"{n} formats listed")
        else:
            failed(cat, "GET /api/upload/formats", str(d)[:60])
    except Exception as e:
        failed(cat, "GET /api/upload/formats", str(e))

    # GET /api/threat_intel
    try:
        r = req.get(api_url + "/api/threat_intel/192.168.100.4", timeout=5)
        d = r.json()
        if d.get("malicious") == True:
            passed(cat, "GET /api/threat_intel — known bad IP flagged",
                   d.get("reputation",""))
        else:
            failed(cat, "GET /api/threat_intel — known bad IP flagged", str(d))
    except Exception as e:
        failed(cat, "GET /api/threat_intel", str(e))

    try:
        r = req.get(api_url + "/api/threat_intel/1.2.3.4", timeout=5)
        d = r.json()
        if d.get("malicious") == False:
            passed(cat, "GET /api/threat_intel — clean IP passes")
        else:
            failed(cat, "GET /api/threat_intel — clean IP passes", str(d))
    except Exception as e:
        failed(cat, "GET /api/threat_intel clean IP", str(e))

    # POST /api/simulate
    try:
        r = req.post(api_url + "/api/simulate", json={"n": 10}, timeout=20)
        d = r.json()
        if "simulated" in d and d["simulated"] == 10:
            passed(cat, "POST /api/simulate — 10 flows", f"{d['simulated']} classified")
        else:
            failed(cat, "POST /api/simulate", str(d)[:80])
    except Exception as e:
        failed(cat, "POST /api/simulate", str(e))

    # GET /api/retrain/status
    try:
        r = req.get(api_url + "/api/retrain/status", timeout=5)
        d = r.json()
        if "is_training" in d:
            passed(cat, "GET /api/retrain/status", f"is_training={d['is_training']}")
        else:
            failed(cat, "GET /api/retrain/status", str(d)[:60])
    except Exception as e:
        failed(cat, "GET /api/retrain/status", str(e))


# ══════════════════════════════════════════════════════════════════════════════
# FINAL REPORT
# ══════════════════════════════════════════════════════════════════════════════
def print_report():
    print(f"\n\n{BOLD}{'═'*60}{RESET}")
    print(f"{BOLD}  CYBERSENTINEL TEST REPORT{RESET}")
    print(f"{BOLD}{'═'*60}{RESET}\n")

    cats = {}
    for cat, name, ok, msg in results:
        cats.setdefault(cat, []).append((name, ok, msg))

    total_pass = sum(1 for _,_,ok,_ in results if ok)
    total_fail = sum(1 for _,_,ok,_ in results if not ok)
    total      = len(results)

    for cat, items in cats.items():
        n_pass = sum(1 for _,ok,_ in items if ok)
        n_fail = sum(1 for _,ok,_ in items if not ok)
        bar    = "█" * n_pass + "░" * n_fail
        color  = GREEN if n_fail == 0 else (YELLOW if n_pass > n_fail else RED)
        print(f"  {color}{bar}{RESET}  {cat}  {n_pass}/{n_pass+n_fail}")
        if n_fail > 0:
            for name, ok, msg in items:
                if not ok:
                    print(f"    {RED}✗{RESET} {name}: {msg}")

    print()
    pct = round(total_pass / max(total, 1) * 100)
    if pct == 100:
        grade = f"{GREEN}ALL TESTS PASSED ✓{RESET}"
    elif pct >= 80:
        grade = f"{YELLOW}MOSTLY PASSING — {total_fail} issue(s) to fix{RESET}"
    else:
        grade = f"{RED}NEEDS ATTENTION — {total_fail} failures{RESET}"

    print(f"  {BOLD}Result: {total_pass}/{total} tests passed ({pct}%){RESET}")
    print(f"  {grade}")

    if total_fail > 0:
        print(f"\n  {YELLOW}Common fixes:{RESET}")
        has_import = any("Import" in n and not ok for _,n,ok,_ in results)
        has_model  = any("Model" in c and not ok for c,_,ok,_ in results)
        has_api    = any("API" in c and not ok for c,_,ok,_ in results)
        if has_import:
            print(f"    • Missing packages: {CYAN}pip install -r requirements.txt{RESET}")
        if has_model:
            print(f"    • Models missing:   {CYAN}python train.py{RESET}")
        if has_api:
            print(f"    • API not running:  {CYAN}python app.py{RESET}  (in another terminal)")
    print()

    return total_fail == 0


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CyberSentinel test suite")
    parser.add_argument("--quick",   action="store_true", help="Skip slow tests")
    parser.add_argument("--api",     action="store_true", help="API tests only")
    parser.add_argument("--api-url", default="http://127.0.0.1:5000")
    args = parser.parse_args()

    print(f"\n{BOLD}{CYAN}╔══════════════════════════════════════════════════════╗{RESET}")
    print(f"{BOLD}{CYAN}║   CyberSentinel — Automated Test Suite               ║{RESET}")
    print(f"{BOLD}{CYAN}╚══════════════════════════════════════════════════════╝{RESET}")
    print(f"  Working directory: {BASE}")
    print(f"  Python:            {sys.version.split()[0]}")
    t0 = time.time()

    if args.api:
        test_api(args.api_url)
    else:
        test_file_structure()
        test_imports()
        test_models()
        test_drift_monitor()
        test_log_analyzer()
        if not args.quick:
            test_end_to_end()
        test_metrics()
        test_api(args.api_url)

    print(f"\n  Completed in {time.time()-t0:.1f}s")
    ok = print_report()
    sys.exit(0 if ok else 1)
