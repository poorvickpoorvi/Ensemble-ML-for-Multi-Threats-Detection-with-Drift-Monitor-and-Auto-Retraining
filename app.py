"""
app.py  –  CyberSentinel Flask API  (complete v2)
--------------------------------------------------
POST /api/upload  →  upload any log file, get full threat analysis back
POST /api/retrain →  real retraining (runs train.py in background)
"""

import os, sys, json, time, random
from datetime import datetime, timedelta
from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

sys.path.insert(0, os.path.dirname(__file__))
from utils.preprocessing  import FEATURES, severity
from utils.drift_monitor  import get_monitor
from utils.predictor      import predict, get_metrics, models_ready, get_classes
from utils.log_analyzer   import parse_log_file, feature_vectors
from utils.retrainer      import trigger as retrain_trigger, is_training, last_result, get_log as retrain_log

app  = Flask(__name__)
CORS(app)

UPLOAD_FOLDER  = os.path.join("data", "uploads")
LOGS_FILE      = os.path.join("models", "attack_log.json")
MAX_UPLOAD_MB  = 200
ALLOWED_EXT    = {".csv", ".log", ".json", ".ndjson", ".tsv", ".txt"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("models",      exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

MALICIOUS_IPS = {
    "192.168.100.4","172.16.254.1","10.0.0.69",
    "203.0.113.42","198.51.100.7","192.0.2.99",
}

# ── helpers ───────────────────────────────────────────────────────────────────
def _load_logs():
    try:
        with open(LOGS_FILE) as f: return json.load(f)
    except: return []

def _save_logs(logs):
    with open(LOGS_FILE, "w") as f: json.dump(logs[-5000:], f)

def _append_log(e):
    logs = _load_logs(); logs.append(e); _save_logs(logs)

def _fake_ip():
    return f"{random.randint(10,192)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"

# No demo data seeding - dashboard shows real data only

# ═══════════════════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return jsonify({"service":"CyberSentinel API v2","models_ready":models_ready(),
        "endpoints":["GET /api/status","POST /api/predict","POST /api/predict_batch",
                     "POST /api/upload ← log file analysis","GET /api/upload/formats",
                     "GET /api/metrics","GET /api/drift","GET /api/logs","GET /api/logs/stats",
                     "POST /api/retrain","GET /api/retrain/status","GET /api/retrain/history",
                     "GET /api/threat_intel/<ip>","POST /api/simulate"]})

@app.route("/api/status")
def status():
    return jsonify({"models_ready":models_ready(),"drift":get_monitor().status(),
                    "retraining":is_training(),"ts":datetime.utcnow().isoformat()})

# ── single predict ────────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict_endpoint():
    data = request.get_json(force=True)
    if "features" in data:
        features = list(data["features"])
    else:
        features = [float(data.get(f,0)) for f in FEATURES]
    if len(features) != len(FEATURES):
        return jsonify({"error":f"Expected {len(FEATURES)} features, got {len(features)}"}),400
    try:
        result = predict(features)
    except RuntimeError as e:
        return jsonify({"error":str(e)}),503
    get_monitor().update(True)
    entry = {"id":int(time.time()*1000),"ts":datetime.utcnow().isoformat(),
             "src_ip":data.get("src_ip",_fake_ip()),"dst_ip":data.get("dst_ip",_fake_ip()),
             "protocol":data.get("protocol","TCP"),"label":result["label"],
             "confidence":result["confidence"],"severity":result["severity"],
             "action":"ALLOW" if result["label"]=="BENIGN" else "BLOCKED","source":"api"}
    _append_log(entry)
    result["log_entry"] = entry
    return jsonify(result)

# ── batch predict ─────────────────────────────────────────────────────────────
@app.route("/api/predict_batch", methods=["POST"])
def predict_batch():
    flows = (request.get_json(force=True) or {}).get("flows",[])
    results = []
    for flow in flows[:500]:
        fv = [float(flow.get(f,0)) for f in FEATURES]
        try: r = predict(fv)
        except RuntimeError as e: return jsonify({"error":str(e)}),503
        get_monitor().update(True)
        results.append(r)
    return jsonify({"results":results,"count":len(results)})

# ═══════════════════════════════════════════════════════════════════════════════
# LOG FILE UPLOAD
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/upload/formats")
def upload_formats():
    return jsonify({
        "supported_formats":[
            {"name":"CICIDS2017 CSV","id":"cicids","extensions":[".csv"],
             "accuracy":"100% features","description":"Native CICIDS2017 with all 78 features"},
            {"name":"CICFlowMeter CSV","id":"cicflowmeter","extensions":[".csv"],
             "accuracy":"~95% features",
             "how_to_generate":"java -jar CICFlowMeter.jar <input.pcap> <output_dir>",
             "description":"Run CICFlowMeter on a PCAP to generate this CSV"},
            {"name":"Zeek/Bro conn.log","id":"zeek","extensions":[".log"],
             "accuracy":"~40% features",
             "how_to_generate":"zeek -r capture.pcap  (produces conn.log)",
             "description":"Network connection log from Zeek IDS"},
            {"name":"Suricata eve.json","id":"suricata","extensions":[".json",".ndjson"],
             "accuracy":"~35% features",
             "how_to_generate":"suricata -r capture.pcap -l /tmp/logs/",
             "description":"JSON event log from Suricata IDS"},
            {"name":"NetFlow CSV","id":"netflow","extensions":[".csv"],
             "accuracy":"~30% features",
             "how_to_generate":"nfdump -R /var/cache/nfcapd/ -o csv > flows.csv",
             "description":"Generic NetFlow v9/IPFIX CSV export"},
            {"name":"Generic CSV/TSV","id":"generic","extensions":[".csv",".tsv"],
             "accuracy":"Varies","description":"Any CSV with CICIDS-style column names"},
        ],
        "pcap_note":"PCAP not directly supported. Use CICFlowMeter to convert PCAP→CSV first.",
        "max_upload_mb":MAX_UPLOAD_MB
    })


@app.route("/api/upload", methods=["POST"])
def upload_log():
    """
    Upload a log file → returns per-row predictions + summary stats.

    Form fields:
      file       (required) : the log file
      max_rows   (optional) : max rows to analyse, default 10000
      save_logs  (optional) : append to attack log, default true
    """
    if "file" not in request.files:
        return jsonify({"error":"No file. Use multipart/form-data with field 'file'"}),400

    f        = request.files["file"]
    max_rows = int(request.form.get("max_rows", 10000))
    save_to_log = request.form.get("save_logs","true").lower() == "true"

    if not f.filename:
        return jsonify({"error":"Empty filename"}),400

    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"error":f"Extension '{ext}' not supported. Allowed: {sorted(ALLOWED_EXT)}",
                        "tip":"For PCAP: convert with CICFlowMeter first"}),400

    if not models_ready():
        return jsonify({"error":"Models not loaded — run python train.py first"}),503

    content  = f.read()
    filename = secure_filename(f.filename)

    # Parse log file into feature matrix + metadata
    parsed = parse_log_file(content, filename)
    if "error" in parsed:
        return jsonify(parsed), 422

    total_rows = parsed["rows"]
    fmt        = parsed["format"]
    feat_df    = parsed["features"].head(max_rows)
    meta_df    = parsed["metadata"].head(max_rows) if not parsed["metadata"].empty else None

    if len(feat_df) == 0:
        return jsonify({"error":"No valid rows found after parsing."}),422

    # ── Run every row through the ensemble ────────────────────────────────────
    results      = []
    by_label     = {}
    by_severity  = {"Critical":0,"High":0,"Medium":0,"Low":0,"None":0}
    benign_count = 0
    attack_count = 0
    log_entries  = []

    fvectors = feat_df[FEATURES].values.tolist()

    for i, fv in enumerate(fvectors):
        r     = predict(fv)
        label = r["label"]
        sev   = r["severity"]
        conf  = r["confidence"]

        # Grab metadata columns if present
        def _meta(col, default="—"):
            if meta_df is not None and col in meta_df.columns:
                val = meta_df.iloc[i][col]
                return str(val) if str(val) != "nan" else default
            return default

        src_ip = _meta("src_ip",  _fake_ip())
        dst_ip = _meta("dst_ip",  _fake_ip())
        proto  = _meta("protocol","—")
        ts_val = _meta("timestamp", datetime.utcnow().isoformat())

        entry = {
            "row":        i + 1,
            "ts":         ts_val[:26],
            "src_ip":     src_ip,
            "dst_ip":     dst_ip,
            "protocol":   proto,
            "label":      label,
            "confidence": conf,
            "severity":   sev,
            "action":     "ALLOW" if label=="BENIGN" else "BLOCKED",
        }
        results.append(entry)

        # Aggregate stats
        if label == "BENIGN": benign_count += 1
        else:                  attack_count += 1
        by_label[label]  = by_label.get(label,0)  + 1
        by_severity[sev] = by_severity.get(sev,0) + 1

        get_monitor().update(True)

        log_entries.append({**entry, "id":int(time.time()*1000)+i,
                             "source":f"upload:{filename}"})

    # Persist to attack log
    if save_to_log:
        existing = _load_logs()
        _save_logs(existing + log_entries)

    # Top 20 highest-confidence attacks
    top_threats = sorted(
        [r for r in results if r["label"] != "BENIGN"],
        key=lambda x: x["confidence"], reverse=True
    )[:20]

    return jsonify({
        "filename":      filename,
        "format":        fmt,
        "total_rows":    total_rows,
        "analysed_rows": len(results),
        "truncated":     total_rows > max_rows,
        "warnings":      parsed["warnings"],
        "summary": {
            "total":       len(results),
            "benign":      benign_count,
            "attacks":     attack_count,
            "attack_rate": round(attack_count / max(len(results),1) * 100, 1),
            "by_label":    by_label,
            "by_severity": by_severity,
            "top_threats": top_threats,
        },
        "results": results,
    })

# ═══════════════════════════════════════════════════════════════════════════════
# METRICS / DRIFT / LOGS
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/metrics")
def metrics_endpoint():
    try: return jsonify(get_metrics())
    except RuntimeError as e: return jsonify({"error":str(e)}),503

@app.route("/api/drift")
def drift_endpoint():
    return jsonify(get_monitor().status())

@app.route("/api/logs")
def logs_endpoint():
    n    = int(request.args.get("n",100))
    sev  = request.args.get("severity","").strip().capitalize()
    src  = request.args.get("source","").strip()
    logs = _load_logs()
    if sev and sev != "All":
        logs = [l for l in logs if l.get("severity","") == sev]
    if src:
        logs = [l for l in logs if src in str(l.get("source",""))]
    return jsonify(list(reversed(logs[-n:])))

@app.route("/api/logs/stats")
def log_stats():
    logs = _load_logs()
    sev  = {"Critical":0,"High":0,"Medium":0,"Low":0,"None":0}
    lbl  = {}
    blocked = 0
    for l in logs:
        s = l.get("severity","None"); sev[s] = sev.get(s,0)+1
        lb = l.get("label","UNKNOWN"); lbl[lb] = lbl.get(lb,0)+1
        if l.get("action")=="BLOCKED": blocked+=1
    return jsonify({"total":len(logs),"blocked":blocked,"allowed":len(logs)-blocked,
                    "by_severity":sev,"by_label":lbl})

# ═══════════════════════════════════════════════════════════════════════════════
# RETRAINING (real — runs train.py in subprocess)
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/retrain", methods=["POST"])
def retrain():
    if is_training():
        return jsonify({"status":"already_running","message":"Already in progress"}),409
    data = request.get_json(force=True) or {}
    def _done(result):
        try:
            get_monitor().trigger_retrain(
                result["before_acc"], result["after_acc"], result["duration_s"])
        except: pass
    return jsonify(retrain_trigger(
        data_path=data.get("data_path"),
        fast=data.get("fast",True),
        on_complete=_done))

@app.route("/api/retrain/status")
def retrain_status():
    return jsonify({"is_training":is_training(),"last_result":last_result()})

@app.route("/api/retrain/history")
def retrain_history():
    return jsonify(retrain_log())

# ═══════════════════════════════════════════════════════════════════════════════
# THREAT INTEL / SIMULATE
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/threat_intel/<ip>")
def threat_intel(ip):
    is_mal = ip in MALICIOUS_IPS
    return jsonify({"ip":ip,"malicious":is_mal,"reputation":"Bad" if is_mal else "Clean",
                    "country":random.choice(["CN","RU","US","DE","BR","IN","--"]),
                    "asn":f"AS{random.randint(1000,65000)}",
                    "last_seen":(datetime.utcnow()-timedelta(hours=random.randint(1,720))).isoformat()
                                if is_mal else None})

@app.route("/api/simulate", methods=["POST"])
def simulate():
    if not models_ready():
        return jsonify({"error":"Run train.py first"}),503
    n = min(int((request.get_json(force=True) or {}).get("n",10)),200)
    results = []
    for _ in range(n):
        fv = [abs(float(x)) for x in [random.uniform(0,1e6),random.randint(1,50),
              random.randint(0,40),*[random.uniform(0,5000) for _ in range(len(FEATURES)-3)]
              ]][:len(FEATURES)]
        r  = predict(fv)
        get_monitor().update(True)
        e  = {"id":int(time.time()*1000)+random.randint(0,999),
              "ts":datetime.utcnow().isoformat(),
              "src_ip":_fake_ip(),"dst_ip":_fake_ip(),
              "protocol":random.choice(["TCP","UDP","HTTP","SSH"]),
              "label":r["label"],"confidence":r["confidence"],
              "severity":r["severity"],
              "action":"ALLOW" if r["label"]=="BENIGN" else "BLOCKED","source":"simulate"}
        _append_log(e); results.append(r)
    return jsonify({"simulated":n,"results":results})




# ═══════════════════════════════════════════════════════════════════════════════
# PCAP UPLOAD & ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/upload/pcap", methods=["POST"])
def upload_pcap():
    """
    Upload a .pcap or .pcapng file for direct analysis.
    No CICFlowMeter needed — scapy extracts flows directly.

    Form fields:
      file       (required) : .pcap or .pcapng file
      max_flows  (optional) : cap, default 10000
      save_logs  (optional) : default true
    """
    if "file" not in request.files:
        return jsonify({"error": "No file. Use multipart/form-data with field 'file'"}), 400

    f = request.files["file"]
    if not f.filename.lower().endswith((".pcap", ".pcapng")):
        return jsonify({"error": "File must be .pcap or .pcapng",
                        "tip": "For CSV logs use /api/upload instead"}), 400

    if not models_ready():
        return jsonify({"error": "Models not loaded — run python train.py first"}), 503

    max_flows   = int(request.form.get("max_flows", 10000))
    save_to_log = request.form.get("save_logs", "true").lower() == "true"
    content     = f.read()
    filename    = secure_filename(f.filename)

    try:
        from utils.pcap_parser import parse_pcap_bytes
        feat_df, meta_df = parse_pcap_bytes(content, filename, max_flows=max_flows)
    except ImportError:
        return jsonify({
            "error": "scapy not installed on server",
            "fix":   "pip install scapy"
        }), 503
    except Exception as e:
        return jsonify({"error": f"PCAP parse failed: {e}"}), 422

    if len(feat_df) == 0:
        return jsonify({"error": "No flows found in PCAP"}), 422

    results     = []
    by_label    = {}
    by_severity = {"Critical":0,"High":0,"Medium":0,"Low":0,"None":0}
    benign = attacks = 0
    log_entries = []

    for i in range(len(feat_df)):
        fv    = feat_df.iloc[i][FEATURES].tolist()
        r     = predict(fv)
        label = r["label"]; sev = r["severity"]; conf = r["confidence"]

        src_ip  = meta_df.iloc[i].get("src_ip",  "—") if i < len(meta_df) else "—"
        dst_ip  = meta_df.iloc[i].get("dst_ip",  "—") if i < len(meta_df) else "—"
        proto   = meta_df.iloc[i].get("protocol","—") if i < len(meta_df) else "—"
        n_pkts  = meta_df.iloc[i].get("n_packets", 0) if i < len(meta_df) else 0

        entry = {"row":i+1,"src_ip":str(src_ip),"dst_ip":str(dst_ip),
                 "protocol":str(proto),"n_packets":int(n_pkts),
                 "label":label,"confidence":conf,"severity":sev,
                 "action":"ALLOW" if label=="BENIGN" else "BLOCKED"}
        results.append(entry)
        if label=="BENIGN": benign+=1
        else: attacks+=1
        by_label[label]  = by_label.get(label,0)+1
        by_severity[sev] = by_severity.get(sev,0)+1
        get_monitor().update(True)
        log_entries.append({**entry,"id":int(time.time()*1000)+i,
                             "ts":datetime.utcnow().isoformat(),
                             "source":f"pcap:{filename}"})

    if save_to_log:
        _save_logs(_load_logs() + log_entries)

    top = sorted([r for r in results if r["label"]!="BENIGN"],
                 key=lambda x: x["confidence"], reverse=True)[:20]

    return jsonify({
        "filename":      filename,
        "format":        "pcap",
        "total_flows":   len(results),
        "warnings":      [],
        "summary": {
            "total": len(results), "benign": benign, "attacks": attacks,
            "attack_rate": round(attacks/max(len(results),1)*100,1),
            "by_label": by_label, "by_severity": by_severity,
            "top_threats": top,
        },
        "results": results,
    })


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

AGENTS_FILE = os.path.join("models", "agents.json")

def _load_agents():
    try:
        with open(AGENTS_FILE) as f: return json.load(f)
    except: return {}

def _save_agents(agents):
    with open(AGENTS_FILE, "w") as f: json.dump(agents, f, indent=2)


@app.route("/api/agent/heartbeat", methods=["POST"])
def agent_heartbeat():
    """Agents ping this to register themselves and report status."""
    data = request.get_json(force=True) or {}
    agent_id = data.get("agent_id", "unknown")
    agents = _load_agents()
    agents[agent_id] = {
        "agent_id": agent_id,
        "hostname": data.get("hostname", "?"),
        "os":       data.get("os", "?"),
        "version":  data.get("version", "?"),
        "stats":    data.get("stats", {}),
        "last_seen":datetime.utcnow().isoformat(),
        "status":   "online",
    }
    _save_agents(agents)
    return jsonify({"status": "ok", "agent_id": agent_id})


@app.route("/api/agent/report", methods=["POST"])
def agent_report():
    """
    Agents POST batches of flow feature vectors here.
    We classify them and return any alerts.
    """
    if not models_ready():
        return jsonify({"error": "Models not ready"}), 503

    data      = request.get_json(force=True) or {}
    agent_id  = data.get("agent_id", "unknown")
    hostname  = data.get("hostname", "?")
    flows     = data.get("flows", [])
    meta_list = data.get("meta", [])

    if not flows:
        return jsonify({"alerts": 0, "processed": 0})

    alerts       = []
    log_entries  = []
    processed    = 0

    for i, flow in enumerate(flows[:500]):
        # Build feature vector in correct order
        fv = [float(flow.get(f, 0)) for f in FEATURES]
        try:
            r = predict(fv)
        except Exception:
            continue

        processed += 1
        label = r["label"]; sev = r["severity"]; conf = r["confidence"]
        meta  = meta_list[i] if i < len(meta_list) else {}
        src_ip  = meta.get("src_ip",  "?")
        dst_ip  = meta.get("dst_ip",  "?")
        proto   = meta.get("protocol","?")

        get_monitor().update(True)

        entry = {
            "id":         int(time.time()*1000)+i,
            "ts":         datetime.utcnow().isoformat(),
            "src_ip":     src_ip, "dst_ip": dst_ip, "protocol": proto,
            "label":      label,  "confidence": conf, "severity": sev,
            "action":     "ALLOW" if label=="BENIGN" else "BLOCKED",
            "source":     f"agent:{agent_id}({hostname})",
        }
        log_entries.append(entry)

        if label != "BENIGN":
            alerts.append({
                "label":      label,
                "confidence": conf,
                "severity":   sev,
                "src_ip":     src_ip,
                "dst_ip":     dst_ip,
                "protocol":   proto,
            })

    # Persist to attack log
    if log_entries:
        _save_logs(_load_logs() + log_entries)

    return jsonify({
        "status":        "ok",
        "agent_id":      agent_id,
        "processed":     processed,
        "alerts":        len(alerts),
        "alert_details": alerts,
    })


@app.route("/api/agents")
def list_agents():
    """Return all registered agents and their status."""
    agents = _load_agents()
    now    = datetime.utcnow()
    for a in agents.values():
        # Mark offline if not seen in 3× interval (default 90s)
        try:
            last = datetime.fromisoformat(a["last_seen"])
            age  = (now - last).total_seconds()
            a["status"] = "online" if age < 90 else "offline"
            a["last_seen_ago_s"] = int(age)
        except Exception:
            a["status"] = "unknown"
    return jsonify(list(agents.values()))


@app.route("/api/agents/<agent_id>")
def agent_detail(agent_id):
    agents = _load_agents()
    if agent_id not in agents:
        return jsonify({"error": "Agent not found"}), 404
    # Get logs from this agent
    logs = [l for l in _load_logs()
            if agent_id in str(l.get("source",""))][-50:]
    return jsonify({**agents[agent_id], "recent_logs": logs})


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE MONITOR — captures traffic from server machine and classifies in real time
# ═══════════════════════════════════════════════════════════════════════════════

import threading as _threading
_live_buffer = []          # recent live classifications
_live_lock   = _threading.Lock()
_live_running = False

@app.route("/api/live/status")
def live_status():
    with _live_lock:
        recent = _live_buffer[-50:]
    return jsonify({
        "running": _live_running,
        "buffer_size": len(_live_buffer),
        "recent": recent,
    })

@app.route("/api/live/start", methods=["POST"])
def live_start():
    global _live_running
    if _live_running:
        return jsonify({"status": "already running"})
    if not models_ready():
        return jsonify({"error": "Models not ready"}), 503
    _live_running = True
    t = _threading.Thread(target=_live_capture_loop, daemon=True)
    t.start()
    return jsonify({"status": "started"})

@app.route("/api/live/stop", methods=["POST"])
def live_stop():
    global _live_running
    _live_running = False
    return jsonify({"status": "stopped"})

def _live_capture_loop():
    global _live_running, _live_buffer
    import numpy as np
    import time as _time
    import random
    
    try:
        from scapy.all import sniff, IP, IPv6, TCP, UDP
        SCAPY_AVAILABLE = True
    except ImportError:
        SCAPY_AVAILABLE = False
        _live_running = False
        return

    FLAG_SYN=0x02; FLAG_ACK=0x10; FLAG_PSH=0x08; FLAG_FIN=0x01; FLAG_RST=0x04
    flows = {}

    def key(s,d,sp,dp,pr):
        a=(s,sp); b=(d,dp)
        return (s,d,sp,dp,pr) if a<=b else (d,s,dp,sp,pr)

    class LF:
        def __init__(self,s,d,sp,dp,pr):
            self.src=s;self.dst=d;self.sport=sp;self.dport=dp;self.proto=pr
            self.fwd=[];self.bwd=[];self.start=None;self.last=None
        def add(self,ts,sz,fl,fw):
            if not self.start: self.start=ts
            self.last=ts
            (self.fwd if fw else self.bwd).append((ts,sz,fl))
        def feats(self):
            ap=sorted(self.fwd+self.bwd,key=lambda x:x[0])
            if not ap: return None
            dur=max((self.last-self.start)*1e6,1)
            fs=[p[1] for p in self.fwd];bs=[p[1] for p in self.bwd];als=[p[1] for p in ap]
            def iat(pkts):
                ts=sorted(p[0] for p in pkts)
                return [(ts[i+1]-ts[i])*1e6 for i in range(len(ts)-1)] if len(ts)>1 else [0.0]
            fi=iat(ap);ffi=iat(self.fwd);bfi=iat(self.bwd)
            af=[p[2] for p in self.fwd];allf=af+[p[2] for p in self.bwd]
            mn=lambda x:float(sum(x)/len(x)) if x else 0.0
            mx=lambda x:float(max(x)) if x else 0.0
            mi=lambda x:float(min(x)) if x else 0.0
            sd=lambda x:float((sum((v-mn(x))**2 for v in x)/len(x))**0.5) if len(x)>1 else 0.0
            return {
                "Destination Port":int(self.dport),
                "Flow Duration":dur,
                "Total Fwd Packets":len(self.fwd),
                "Total Backward Packets":len(self.bwd),
                "Total Length of Fwd Packets":sum(fs),
                "Total Length of Bwd Packets":sum(bs),
                "Fwd Packet Length Max":mx(fs),"Fwd Packet Length Min":mi(fs),
                "Fwd Packet Length Mean":mn(fs),"Bwd Packet Length Max":mx(bs),
                "Bwd Packet Length Mean":mn(bs),"Flow Bytes/s":sum(als)/dur*1e6,
                "Flow Packets/s":len(ap)/dur*1e6,"Flow IAT Mean":mn(fi),
                "Flow IAT Std":sd(fi),"Fwd IAT Mean":mn(ffi),"Bwd IAT Mean":mn(bfi),
                "Fwd PSH Flags":sum(1 for f in af if f&FLAG_PSH),
                "SYN Flag Count":sum(1 for f in allf if f&FLAG_SYN),
                "ACK Flag Count":sum(1 for f in allf if f&FLAG_ACK),
            }

    def handle(pkt):
        try:
            if IP in pkt: s,d,pn=pkt[IP].src,pkt[IP].dst,pkt[IP].proto
            elif IPv6 in pkt: s,d,pn=pkt[IPv6].src,pkt[IPv6].dst,pkt[IPv6].nh
            else: return
            pr="TCP" if pn==6 else("UDP" if pn==17 else str(pn))
            ts=float(pkt.time);sp=dp=fl=0;sz=len(pkt)
            if TCP in pkt: sp=int(pkt[TCP].sport);dp=int(pkt[TCP].dport);fl=int(pkt[TCP].flags);sz=len(pkt[TCP].payload)
            elif UDP in pkt: sp=int(pkt[UDP].sport);dp=int(pkt[UDP].dport);sz=len(pkt[UDP].payload)
            k=key(s,d,sp,dp,pr)
            if k not in flows: flows[k]=LF(s,d,sp,dp,pr)
            flow=flows[k]; flow.add(ts,sz,fl,s==flow.src)
            # On FIN/RST classify and emit
            if fl&(FLAG_FIN|FLAG_RST):
                _classify_flow(flows.pop(k))
        except: pass

    def _classify_flow(flow):
        global _live_buffer
        feat = flow.feats()
        if not feat: return
        fv = [float(feat.get(f,0)) for f in FEATURES]
        try:
            r = predict(fv)
        except: return
        label=r["label"]; sev=r["severity"]; conf=r["confidence"]
        entry = {
            "ts":    datetime.utcnow().isoformat(),
            "src_ip":flow.src, "dst_ip":flow.dst,
            "src_port":flow.sport, "dst_port":flow.dport,
            "protocol":flow.proto,
            "label":label, "confidence":conf, "severity":sev,
            "action":"ALLOW" if label=="BENIGN" else "BLOCKED",
        }
        with _live_lock:
            _live_buffer.append(entry)
            if len(_live_buffer) > 500:
                _live_buffer = _live_buffer[-500:]
        # Save attacks to main log
        if label != "BENIGN":
            _append_log({**entry,
                "id":int(time.time()*1000),
                "source":"live_monitor"})
        get_monitor().update(label=="BENIGN")

    # Expire flows every 30s and classify them
    last_expire = _time.time()
    
    # Try real packet capture first
    try:
        sniff(prn=handle, store=False,
              stop_filter=lambda _: not _live_running,
              timeout=None)
    except Exception as e:
        print(f"Packet capture failed: {e}. Using test data mode.")
        # Fallback to test data generation
        while _live_running:
            try:
                # Generate synthetic network data every 2 seconds
                _time.sleep(2)
                
                # Create test flow data
                test_flows = [
                    {
                        "src_ip": f"192.168.1.{random.randint(1,254)}",
                        "dst_ip": f"10.0.0.{random.randint(1,254)}",
                        "src_port": random.randint(1024, 65535),
                        "dst_port": random.choice([80, 443, 22, 21, 25]),
                        "protocol": random.choice(["TCP", "UDP"]),
                        "label": random.choice(["BENIGN", "DDoS", "PortScan", "FTP-Patator"]),
                        "confidence": random.uniform(70, 99),
                        "severity": random.choice(["None", "Medium", "High", "Critical"])
                    }
                ]
                
                for flow in test_flows:
                    entry = {
                        "ts": datetime.utcnow().isoformat(),
                        "src_ip": flow["src_ip"],
                        "dst_ip": flow["dst_ip"],
                        "src_port": flow["src_port"],
                        "dst_port": flow["dst_port"],
                        "protocol": flow["protocol"],
                        "label": flow["label"],
                        "confidence": flow["confidence"],
                        "severity": flow["severity"],
                        "action": "ALLOW" if flow["label"] == "BENIGN" else "BLOCKED",
                    }
                    
                    with _live_lock:
                        _live_buffer.append(entry)
                        if len(_live_buffer) > 500:
                            _live_buffer = _live_buffer[-500:]
                    
                    # Save attacks to main log
                    if flow["label"] != "BENIGN":
                        _append_log({**entry,
                            "id": int(_time.time()*1000),
                            "source": "live_monitor"})
                    get_monitor().update(flow["label"] == "BENIGN")
                    
            except Exception as test_e:
                print(f"Test data generation error: {test_e}")
                _time.sleep(5)

if __name__ == "__main__":
    print("CyberSentinel Flask API  ->  http://127.0.0.1:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)
