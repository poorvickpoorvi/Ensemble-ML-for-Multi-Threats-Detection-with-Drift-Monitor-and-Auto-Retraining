"""
CyberSentinel – Concept Drift Monitor (ADWIN implementation)
Uses a pure-Python ADWIN implementation (no external dependencies).
"""
import os, sys, json, time, threading, math
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ENSEMBLE_PATH, SCALER_PATH, ENCODER_PATH, METRICS_PATH,
                    MODELS_DIR, RETRAIN_THRESHOLD, DRIFT_WARNING)


class ADWIN:
    """
    Pure-Python ADWIN (Adaptive Windowing) drift detector.
    Mirrors the behavior of river.drift.ADWIN without the dependency.
    """
    def __init__(self, delta=0.002):
        self.delta         = delta
        self.window        = []
        self.drift_detected = False
        self.total         = 0
        self.variance      = 0.0
        self.mean          = 0.0

    def update(self, value: float):
        self.drift_detected = False
        self.window.append(float(value))
        self.total += 1
        # Keep window capped at 1000 for performance
        if len(self.window) > 1000:
            self.window.pop(0)
        if len(self.window) < 32:
            return
        # Test all possible split points
        n = len(self.window)
        total_mean = sum(self.window) / n
        for i in range(16, n - 16, 4):
            w0 = self.window[:i]
            w1 = self.window[i:]
            m0 = sum(w0) / len(w0)
            m1 = sum(w1) / len(w1)
            n0, n1 = len(w0), len(w1)
            # ADWIN epsilon_cut criterion
            m = 1/n0 + 1/n1
            epsilon = math.sqrt(0.5 * m * math.log(4 * n / self.delta))
            if abs(m0 - m1) > epsilon:
                self.drift_detected = True
                # Remove old window half
                self.window = self.window[i:]
                break
        if self.window:
            self.mean = sum(self.window) / len(self.window)

    def reset(self):
        self.window = []
        self.drift_detected = False
        self.total = 0


class DriftMonitor:
    """Wraps ADWIN to track rolling prediction accuracy."""

    def __init__(self):
        self.adwin             = ADWIN()
        self.lock              = threading.Lock()
        self.status            = "STABLE"
        self.current_accuracy  = 1.0
        self.window_size       = 0
        self.warnings          = 0
        self.drift_count       = 0
        self.retrain_count     = 0
        self.last_drift_time   = None
        self.last_retrain_time = None
        self.accuracy_history  = []
        self.event_log         = []
        self._load_state()

    def _load_state(self):
        if os.path.exists(METRICS_PATH):
            try:
                with open(METRICS_PATH) as f:
                    data = json.load(f)
                self.status        = data.get("drift_status", "STABLE")
                self.retrain_count = data.get("retrain_count", 0)
                ens = data.get("models", {}).get("ensemble", {})
                self.current_accuracy = ens.get("accuracy", 1.0)
            except Exception:
                pass

    def _save_state(self):
        if not os.path.exists(METRICS_PATH):
            return
        try:
            with open(METRICS_PATH) as f:
                data = json.load(f)
            data["drift_status"]  = self.status
            data["retrain_count"] = self.retrain_count
            data["last_retrain"]  = self.last_retrain_time
            with open(METRICS_PATH, "w") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    def update(self, y_true: int, y_pred: int):
        correct = int(y_true == y_pred)
        with self.lock:
            self.adwin.update(correct)
            self.window_size += 1
            ts = datetime.now().isoformat()
            self.accuracy_history.append((ts, float(correct)))
            if len(self.accuracy_history) > 500:
                self.accuracy_history = self.accuracy_history[-500:]
            recent = [a[1] for a in self.accuracy_history[-100:]]
            self.current_accuracy = float(np.mean(recent)) if recent else 1.0
            t_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if self.adwin.drift_detected:
                self.drift_count += 1
                self.last_drift_time = t_str
                self.status = "DRIFT"
                self._log_event("DRIFT", f"ADWIN drift detected (#{self.drift_count})")
                self._auto_retrain()
            elif self.current_accuracy < RETRAIN_THRESHOLD:
                self._log_event("RETRAIN_TRIGGER",
                    f"Accuracy {self.current_accuracy*100:.1f}% < {RETRAIN_THRESHOLD*100:.0f}% threshold")
                self._auto_retrain()
            elif self.current_accuracy < DRIFT_WARNING:
                if self.status not in ("WARNING", "RETRAINING"):
                    self.warnings += 1
                    self.status = "WARNING"
                    self._log_event("WARNING",
                        f"Accuracy {self.current_accuracy*100:.1f}% approaching threshold")
            else:
                if self.status not in ("STABLE", "RETRAINING"):
                    self.status = "STABLE"
                    self._log_event("STABLE", "Accuracy back to normal")
        return self.status

    def _log_event(self, event_type, message):
        entry = {
            "timestamp":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "type":        event_type,
            "message":     message,
            "accuracy":    round(self.current_accuracy * 100, 2),
            "drift_count": self.drift_count,
        }
        self.event_log.insert(0, entry)
        self.event_log = self.event_log[:100]
        print(f"  [DriftMonitor] {event_type}: {message}")

    def _auto_retrain(self):
        self.status = "RETRAINING"
        t = threading.Thread(target=self._retrain_job, daemon=True)
        t.start()

    def _retrain_job(self):
        print("  [DriftMonitor] Auto-retraining started ...")
        try:
            from train import train
            _, _, _, metrics = train(n_samples=20000)
            self.retrain_count += 1
            self.last_retrain_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ens = metrics.get("ensemble", {})
            self.current_accuracy = ens.get("accuracy", self.current_accuracy)
            self.adwin.reset()
            self.window_size = 0
            self.accuracy_history = []
            self.status = "STABLE"
            self._log_event("RETRAINED",
                f"Retrain #{self.retrain_count} done. New acc: {self.current_accuracy*100:.2f}%")
            self._save_state()
        except Exception as e:
            self.status = "STABLE"
            print(f"  [DriftMonitor] Retrain failed: {e}")

    def get_status(self) -> dict:
        with self.lock:
            recent = [a[1] for a in self.accuracy_history[-100:]]
            return {
                "status":            self.status,
                "current_accuracy":  round(self.current_accuracy * 100, 2),
                "window_size":       self.window_size,
                "warnings":          self.warnings,
                "drift_count":       self.drift_count,
                "retrain_count":     self.retrain_count,
                "last_drift_time":   self.last_drift_time,
                "last_retrain_time": self.last_retrain_time,
                "event_log":         self.event_log[:10],
                "accuracy_trend":    [round(a*100, 2) for a in recent[-30:]],
            }


_monitor_instance = None

def get_monitor() -> DriftMonitor:
    global _monitor_instance
    if _monitor_instance is None:
        _monitor_instance = DriftMonitor()
    return _monitor_instance
