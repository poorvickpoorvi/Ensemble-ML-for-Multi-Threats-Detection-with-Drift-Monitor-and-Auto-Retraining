"""
CyberSentinel – One-Click Launcher
python run.py                     # train + start all
python run.py --skip-train        # skip if model exists
python run.py --data-dir /path    # use real CICIDS2017 data
python run.py --samples 100000    # synthetic data size
"""
import os, sys, time, argparse, subprocess, signal, webbrowser

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "models", "ensemble_model.pkl")

def banner():
    print("""
╔══════════════════════════════════════════════════════╗
║          🛡️  CyberSentinel Launcher                  ║
║   Ensemble ML Framework for DDoS Threat Detection    ║
║   Karpagam Institute of Technology, Coimbatore       ║
╚══════════════════════════════════════════════════════╝
""")

def run_training(data_dir=None, n_samples=50000):
    print("▶ Step 1/3: Training ML models ...")
    cmd = [sys.executable, os.path.join(BASE_DIR, "train.py"), "--samples", str(n_samples)]
    if data_dir:
        cmd += ["--data-dir", data_dir]
    result = subprocess.run(cmd, cwd=BASE_DIR)
    if result.returncode != 0:
        print("✗ Training failed."); sys.exit(1)
    print("✓ Training complete!\n")

def main():
    banner()
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--data-dir",   type=str, default=None)
    parser.add_argument("--samples",    type=int, default=50000)
    args = parser.parse_args()

    if args.skip_train and os.path.exists(MODEL_FILE):
        print("▶ Step 1/3: Skipping training (model already exists)")
    else:
        if not os.path.exists(MODEL_FILE):
            print("  No trained model found. Training now ...")
        run_training(args.data_dir, args.samples)

    print("▶ Step 2/3: Starting Flask API on http://localhost:5000 ...")
    flask_proc = subprocess.Popen(
        [sys.executable, os.path.join(BASE_DIR, "app.py")], cwd=BASE_DIR)
    time.sleep(3)
    if flask_proc.poll() is not None:
        print("✗ Flask API failed to start."); sys.exit(1)
    print(f"  ✓ Flask API running (PID {flask_proc.pid})")

    print("▶ Step 3/3: Starting Streamlit dashboard on http://localhost:8501 ...")
    streamlit_proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run",
         os.path.join(BASE_DIR, "dashboard.py"),
         "--server.headless", "true",
         "--server.port", "8501"],
        cwd=BASE_DIR)
    time.sleep(4)
    print(f"  ✓ Dashboard running (PID {streamlit_proc.pid})")

    print("""
╔══════════════════════════════════════════════════════╗
║  ✅ CyberSentinel is running!                        ║
║                                                      ║
║  📊 Dashboard : http://localhost:8501                ║
║  🔌 Flask API : http://localhost:5000                ║
║                                                      ║
║  Press Ctrl+C to stop all services                   ║
╚══════════════════════════════════════════════════════╝
""")
    try:
        webbrowser.open("http://localhost:8501")
    except Exception:
        pass

    def shutdown(sig, frame):
        print("\n⏹  Shutting down CyberSentinel ...")
        flask_proc.terminate(); streamlit_proc.terminate()
        print("✓ All services stopped."); sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    try:
        while True:
            time.sleep(1)
            if flask_proc.poll() is not None:
                print("⚠  Flask restarting ...")
                flask_proc = subprocess.Popen(
                    [sys.executable, os.path.join(BASE_DIR, "app.py")], cwd=BASE_DIR)
    except KeyboardInterrupt:
        shutdown(None, None)

if __name__ == "__main__":
    main()
