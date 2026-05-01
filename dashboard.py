"""
dashboard.py  -  CyberSentinel SIEM Dashboard  (clean final version)
"""

import streamlit as st
import requests, json, time, io
from datetime import datetime
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

API = "http://127.0.0.1:5000"

st.set_page_config(page_title="CyberSentinel SIEM", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
body,.stApp{background:#0A0F1E;color:#E8EAF0}
.stApp header{background:#0A0F1E}
[data-testid="stSidebar"]{background:#060E1E;border-right:1px solid #1A3060}
[data-testid="metric-container"]{background:#0D2045;border:1px solid #1A3060;border-radius:8px;padding:16px}
h1,h2,h3{color:#FFFFFF}
.stButton>button{background:#1565C0;color:white;border:none;border-radius:6px;padding:6px 18px}
.stButton>button:hover{background:#1976D2}
</style>
""", unsafe_allow_html=True)

DARK = dict(paper_bgcolor="#0D2045", plot_bgcolor="#0A0F1E",
            font=dict(color="#E8EAF0", family="Calibri"),
            margin=dict(l=40, r=20, t=40, b=40))
SEV = {"Critical":"#FF1744","High":"#FF9100","Medium":"#9C27B0","Low":"#1565C0","None":"#00796B"}

# ── helpers ───────────────────────────────────────────────────────────────────
def api(path, default=None):
    try:
        r = requests.get(API+path, timeout=4); r.raise_for_status(); return r.json()
    except: return default

def api_post(path, payload=None, files=None, data=None, default=None):
    try:
        if files: r = requests.post(API+path, files=files, data=data, timeout=300)
        else:     r = requests.post(API+path, json=payload, timeout=15)
        r.raise_for_status(); return r.json()
    except Exception as e: return default or {"error": str(e)}

def sev_style(v):
    c = SEV.get(v, "#555"); return f"background:{c};color:white;font-weight:bold"

def action_style(v):
    return f"color:{'#FF1744' if v=='BLOCKED' else '#00796B'};font-weight:bold"

def show_analysis(result, filename):
    if not result: st.error("No response"); return
    if "error" in result:
        st.error(f"Error: {result['error']}")
        if "tip" in result: st.info(result["tip"])
        return
    for w in result.get("warnings", []): st.warning(w)
    sm  = result.get("summary", {})
    cnt = result.get("analysed_rows") or result.get("total_flows", 0)
    st.success(f"✅ {cnt:,} flows analysed from `{filename}`")
    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("Total",       sm.get("total", 0))
    k2.metric("Benign",      sm.get("benign", 0))
    k3.metric("Attacks",     sm.get("attacks", 0))
    k4.metric("Attack Rate", f"{sm.get('attack_rate',0)}%")
    k5.metric("Critical",    sm.get("by_severity",{}).get("Critical",0))
    st.markdown("---")
    c1,c2 = st.columns(2)
    with c1:
        bl = sm.get("by_label", {})
        if bl:
            df_l = pd.DataFrame(list(bl.items()), columns=["Class","Count"]).sort_values("Count",ascending=False)
            colors = ["#FF1744" if t!="BENIGN" else "#00E676" for t in df_l["Class"]]
            fig = go.Figure(go.Bar(x=df_l["Class"], y=df_l["Count"], marker_color=colors,
                                   text=df_l["Count"], textposition="outside", textfont_color="#E8EAF0"))
            fig.update_layout(title="Classification Results", **DARK,
                              xaxis=dict(tickangle=-30, color="#90A4AE"),
                              yaxis=dict(color="#90A4AE", gridcolor="#1A3060"))
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        sd = {k:v for k,v in sm.get("by_severity",{}).items() if v>0}
        if sd:
            fig2 = go.Figure(go.Pie(labels=list(sd.keys()), values=list(sd.values()),
                                    marker_colors=[SEV.get(k,"#888") for k in sd],
                                    hole=0.4, textfont_color="white"))
            fig2.update_layout(title="Severity Breakdown", **DARK, legend=dict(font_color="#E8EAF0"))
            st.plotly_chart(fig2, use_container_width=True)
    top = sm.get("top_threats", [])
    if top:
        st.subheader("🔴 Top Threats")
        df_top = pd.DataFrame(top)
        cols = [c for c in ["row","src_ip","dst_ip","protocol","label","confidence","severity","action"] if c in df_top.columns]
        st.dataframe(df_top[cols].style.applymap(sev_style, subset=["severity"]),
                     use_container_width=True, height=300)
    with st.expander(f"Full Results ({cnt:,} rows)"):
        df_all = pd.DataFrame(result.get("results", []))
        if not df_all.empty:
            ac = [c for c in ["row","src_ip","dst_ip","protocol","label","confidence","severity","action"] if c in df_all.columns]
            st.dataframe(df_all[ac], use_container_width=True, height=400)
            st.download_button("⬇ Download CSV", df_all[ac].to_csv(index=False),
                               f"analysis_{filename}.csv", "text/csv")

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ CyberSentinel")
    st.markdown("*AI-Powered SIEM Platform*")
    st.markdown("---")
    page = st.radio("Navigation", [
        "🔴 Live Monitor",
        "📂 Analyze Log / PCAP",
        "📡 Agent Monitor",
        "📋 Attack Logs",
        "🔄 Drift Monitor",
        "🤖 Model Stats",
        "🔍 Threat Intel",
    ])
    st.markdown("---")
    status = api("/api/status", {}) or {}
    ok = status.get("models_ready", False)
    st.success("✅ Models Ready") if ok else st.error("❌ Run train.py")
    agents = api("/api/agents", []) or []
    online = sum(1 for a in agents if a.get("status") == "online")
    if agents: st.info(f"📡 {online}/{len(agents)} agents online")
    st.markdown("---")
    st.caption("CICIDS2017 · RF+XGBoost+SVM+KNN · ADWIN")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE MONITOR
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🔴 Live Monitor":
    st.title("🔴 Live Network Monitor")

    live       = api("/api/live/status", {}) or {}
    is_running = live.get("running", False)

    col1, col2, col3 = st.columns([1,1,4])
    with col1:
        if not is_running:
            if st.button("▶️ Start Capture", type="primary"):
                r = api_post("/api/live/start", {})
                if r and "error" not in r:
                    st.success("Started!")
                    time.sleep(1); st.rerun()
                else:
                    err = (r or {}).get("error","Unknown")
                    st.error(f"Error: {err}")
                    if "scapy" in str(err).lower():
                        st.code("pip install scapy")
                    elif "root" in str(err).lower() or "Models" in str(err):
                        st.info("Run:  sudo python3 app.py")
        else:
            if st.button("⏹️ Stop Capture"):
                api_post("/api/live/stop", {}); st.rerun()
    with col2:
        auto = st.checkbox("Auto-refresh (3s)", value=is_running)
    with col3:
        if is_running:
            st.markdown("🟢 &nbsp; **CAPTURING LIVE TRAFFIC**", unsafe_allow_html=True)
        else:
            st.markdown("⚫ &nbsp; Stopped")

    st.markdown("---")
    recent = live.get("recent", [])

    if not recent:
        st.info("""
**No live data yet.**

**Option 1 — Start live capture** (click button above)
- Requires: `sudo python3 app.py`  (root needed for packet capture)

**Option 2 — Upload a log/PCAP file**
- Go to **📂 Analyze Log / PCAP** tab

**Option 3 — Run the network agent**
```bash
sudo python3 agent.py --server http://127.0.0.1:5000
```
        """)
    else:
        total = len(recent)
        attacks = [r for r in recent if r.get("label") != "BENIGN"]
        benign  = [r for r in recent if r.get("label") == "BENIGN"]

        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("Live Flows",  total)
        c2.metric("Attacks",     len(attacks))
        c3.metric("Benign",      len(benign))
        c4.metric("Attack Rate", f"{len(attacks)/max(total,1)*100:.1f}%")
        c5.metric("Buffer",      live.get("buffer_size", 0))

        left, right = st.columns([2,1])
        with left:
            df_r = pd.DataFrame(recent)
            if "label" in df_r.columns:
                vc = df_r["label"].value_counts().reset_index()
                vc.columns = ["Label","Count"]
                colors = ["#FF1744" if t!="BENIGN" else "#00E676" for t in vc["Label"]]
                fig = go.Figure(go.Bar(x=vc["Label"], y=vc["Count"], marker_color=colors,
                                       text=vc["Count"], textposition="outside", textfont_color="#E8EAF0"))
                fig.update_layout(title="Live Classification", **DARK,
                                  xaxis=dict(tickangle=-30, color="#90A4AE"),
                                  yaxis=dict(color="#90A4AE", gridcolor="#1A3060"))
                st.plotly_chart(fig, use_container_width=True)
        with right:
            by_sev = {}
            for r in recent:
                s = r.get("severity","None"); by_sev[s] = by_sev.get(s,0)+1
            sd = {k:v for k,v in by_sev.items() if v>0}
            if sd:
                fig2 = go.Figure(go.Pie(labels=list(sd.keys()), values=list(sd.values()),
                                        marker_colors=[SEV.get(k,"#888") for k in sd],
                                        hole=0.45, textfont_color="white"))
                fig2.update_layout(title="Severity", **DARK, legend=dict(font_color="#E8EAF0"))
                st.plotly_chart(fig2, use_container_width=True)

        st.subheader("📡 Live Feed")
        df_live = pd.DataFrame(list(reversed(recent)))
        cols = [c for c in ["ts","src_ip","dst_ip","protocol","label","confidence","severity","action"] if c in df_live.columns]
        st.dataframe(df_live[cols].style.applymap(sev_style, subset=["severity"]).applymap(action_style, subset=["action"]),
                     use_container_width=True, height=400)

        crits = [r for r in attacks if r.get("severity") == "Critical"]
        if crits:
            st.error(f"🚨 {len(crits)} CRITICAL threats detected!")
            for c in crits[:3]:
                st.error(f"  {c.get('label')} — {c.get('src_ip')} → {c.get('dst_ip')}  ({c.get('confidence',0):.1f}%)")

    if auto:
        time.sleep(3); st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYZE LOG / PCAP
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Analyze Log / PCAP":
    st.title("📂 Analyze Log File or PCAP")
    tab_csv, tab_pcap = st.tabs(["📄 Log File (CSV / Zeek / Suricata)", "🦈 PCAP File"])

    with tab_csv:
        with st.expander("Supported formats"):
            fmts = (api("/api/upload/formats", {}) or {}).get("supported_formats", [])
            for f in fmts:
                st.markdown(f"**{f['name']}** — {f['description']}")
                if "how_to_generate" in f: st.code(f["how_to_generate"], language="bash")
                st.markdown("---")
        c1,c2 = st.columns([2,1])
        with c1: up_csv = st.file_uploader("Choose log file", type=["csv","log","json","ndjson","tsv","txt"])
        with c2:
            max_rows  = st.number_input("Max rows",100,100000,10000,step=1000)
            save_csv  = st.checkbox("Save to log",True,key="sv_csv")
        if up_csv and st.button("🚀 Analyse CSV"):
            if not ok: st.error("Run train.py first")
            else:
                with st.spinner("Classifying..."):
                    r = api_post("/api/upload",
                        files={"file":(up_csv.name, io.BytesIO(up_csv.getvalue()), "application/octet-stream")},
                        data={"max_rows":str(max_rows),"save_logs":"true" if save_csv else "false"})
                show_analysis(r, up_csv.name)

    with tab_pcap:
        st.markdown("Upload **.pcap** or **.pcapng** — scapy extracts flows automatically.\n\n"
                    "```bash\nsudo tcpdump -i eth0 -w capture.pcap -G 60 -W 1\n```")
        c1,c2 = st.columns([2,1])
        with c1: up_pcap = st.file_uploader("Choose PCAP", type=["pcap","pcapng"])
        with c2:
            max_flows = st.number_input("Max flows",100,50000,5000,step=1000)
            save_pcap = st.checkbox("Save to log",True,key="sv_pcap")
        if up_pcap:
            size_mb = len(up_pcap.getvalue())/1024/1024
            st.info(f"📦 {up_pcap.name}  ({size_mb:.1f} MB)")
            if st.button("🦈 Analyse PCAP"):
                if not ok: st.error("Run train.py first")
                else:
                    with st.spinner("Extracting flows... (1-2 min for large files)"):
                        r = api_post("/api/upload/pcap",
                            files={"file":(up_pcap.name, io.BytesIO(up_pcap.getvalue()), "application/octet-stream")},
                            data={"max_flows":str(max_flows),"save_logs":"true" if save_pcap else "false"})
                    show_analysis(r, up_pcap.name)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: AGENT MONITOR
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📡 Agent Monitor":
    st.title("📡 Network Agent Monitor")
    agents = api("/api/agents", []) or []

    if not agents:
        st.info("No agents connected yet.")
        st.markdown("---")
        server_ip = st.text_input("Your server IP", "192.168.1.100")
        st.subheader("Deploy an agent on any device in your network")
        st.code(f"""
pip install scapy requests psutil
sudo python3 agent.py --server http://{server_ip}:5000

# As a background service:
sudo python3 agent.py --server http://{server_ip}:5000 --install-service
        """, language="bash")
    else:
        st.subheader(f"Connected Agents ({len(agents)})")
        cols = st.columns(min(len(agents), 4))
        for i, agent in enumerate(agents):
            with cols[i % 4]:
                icon = "🟢" if agent.get("status") == "online" else "🔴"
                s = agent.get("stats", {})
                st.markdown(f"""
<div style="background:#0D2045;border:1px solid #1A3060;border-radius:8px;padding:14px;margin-bottom:10px">
<b>{icon} {agent.get('hostname','?')}</b><br>
<small style="color:#90A4AE">{agent.get('agent_id','?')}</small><br>
<small style="color:#90A4AE">OS: {agent.get('os','?')}</small><br>
<small style="color:#90A4AE">Flows: {s.get('flows_sent',0):,} | Alerts: {s.get('alerts',0)}</small>
</div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        names = {a.get("hostname","?"): a.get("agent_id") for a in agents}
        sel   = st.selectbox("View agent detail", list(names.keys()))
        detail = api(f"/api/agents/{names[sel]}", {}) or {}
        if detail:
            c1,c2,c3,c4 = st.columns(4)
            s = detail.get("stats", {})
            c1.metric("Flows", s.get("flows_sent",0))
            c2.metric("Alerts", s.get("alerts",0))
            c3.metric("Errors", s.get("errors",0))
            c4.metric("Status", detail.get("status","?").upper())
            logs = detail.get("recent_logs", [])
            if logs:
                df = pd.DataFrame(logs)
                cs = [c for c in ["ts","src_ip","dst_ip","label","confidence","severity","action"] if c in df.columns]
                st.dataframe(df[cs].style.applymap(sev_style, subset=["severity"]),
                             use_container_width=True, height=300)
            else:
                st.info("No events yet from this agent.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ATTACK LOGS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Attack Logs":
    st.title("📋 Attack Logs")
    c1,c2,c3 = st.columns([1,1,2])
    with c1: sev_f = st.selectbox("Severity",["ALL","Critical","High","Medium","Low","None"])
    with c2: n_f   = st.selectbox("Show last",[50,100,200,500],index=1)
    with c3:
        src_f = st.text_input("Source","",placeholder="live_monitor, upload, agent...")
        if st.button("🔄 Refresh"): st.rerun()

    url = f"/api/logs?n={n_f}"
    if sev_f != "ALL": url += f"&severity={sev_f}"
    if src_f:          url += f"&source={src_f}"
    logs  = api(url, []) or []
    stats = api("/api/logs/stats", {}) or {}
    bs    = stats.get("by_severity", {})

    k1,k2,k3,k4,k5,k6 = st.columns(6)
    k1.metric("Total",    stats.get("total",0))
    k2.metric("Critical", bs.get("Critical",0))
    k3.metric("High",     bs.get("High",0))
    k4.metric("Medium",   bs.get("Medium",0))
    k5.metric("Low",      bs.get("Low",0))
    k6.metric("Blocked",  stats.get("blocked",0))
    st.markdown("---")

    if logs:
        df = pd.DataFrame(logs)
        cols = [c for c in ["ts","src_ip","dst_ip","protocol","label","confidence","severity","action","source"] if c in df.columns]
        st.dataframe(df[cols].style.applymap(sev_style,subset=["severity"]).applymap(action_style,subset=["action"]),
                     use_container_width=True, height=500)
        st.download_button("⬇ Export CSV", df[cols].to_csv(index=False), "logs.csv", "text/csv")
    else:
        st.info("No logs yet. Start live capture or upload a log file.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DRIFT MONITOR
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔄 Drift Monitor":
    st.title("🔄 Concept Drift Monitor — ADWIN")
    drift = api("/api/drift", {}) or {}
    dst   = drift.get("status","UNKNOWN")
    badge = {"STABLE":"🟢","WARNING":"🟡","DRIFT DETECTED":"🔴"}.get(dst,"⚪")
    st.markdown(f"### {badge} {dst}")
    st.markdown("---")
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Rolling Accuracy",  f"{drift.get('rolling_accuracy','—')}%")
    c2.metric("Window Size",       drift.get("window_size",0))
    c3.metric("Total Predictions", drift.get("total_predictions",0))
    c4.metric("Drift Events",      drift.get("drift_count",0))
    c5.metric("Warnings",          drift.get("warning_count",0))

    ah = drift.get("accuracy_history", [])
    if ah:
        df_a = pd.DataFrame(ah)
        fig  = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(len(df_a))), y=df_a["acc"],
                                 mode="lines+markers", line=dict(color="#00BCD4",width=2),
                                 fill="tozeroy", fillcolor="rgba(0,188,212,0.08)"))
        fig.add_hline(y=90, line_dash="dash", line_color="#FF1744",
                      annotation_text="Retrain threshold", annotation_font_color="#FF1744")
        fig.update_layout(title="Rolling Accuracy", **DARK,
                          xaxis=dict(title="Batch",color="#90A4AE"),
                          yaxis=dict(color="#90A4AE",gridcolor="#1A3060",range=[75,101]))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Accuracy history appears after predictions are made.")

    c1,c2 = st.columns(2)
    with c1:
        st.subheader("⚡ Manual Retrain")
        fast = st.checkbox("Fast mode",True)
        if st.button("🔁 Trigger Retraining"):
            r = api_post("/api/retrain", {"fast": fast})
            if r and r.get("status")=="started": st.success(f"Started — {r['job_id']}")
            elif r and r.get("status")=="already_running": st.warning("Already running!")
            else: st.error(str(r))
    with c2:
        st.subheader("📜 Retrain History")
        hist = api("/api/retrain/history", []) or []
        if hist:
            df_h = pd.DataFrame(hist)
            cs = [c for c in ["started_at","status","before_acc","after_acc","duration_s"] if c in df_h.columns]
            st.dataframe(df_h[cs], use_container_width=True, height=220)
        else:
            st.info("No retrain events yet.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL STATS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Stats":
    st.title("🤖 Model Performance")
    mets = api("/api/metrics", {})
    if not mets: st.error("Run train.py first"); st.stop()

    mblock = mets.get("models", mets)
    ens    = mblock.get("ensemble", {})
    def pct(v): return f"{v*100:.2f}%" if v and v<1 else f"{v:.2f}%"

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Accuracy",  pct(ens.get("accuracy",0)), delta="vs 89% baseline")
    c2.metric("Precision", pct(ens.get("precision",0)))
    c3.metric("Recall",    pct(ens.get("recall",0)))
    c4.metric("F1-Score",  pct(ens.get("f1",0)))
    st.markdown("---")

    rows = []
    for name, key in [("Ensemble","ensemble"),("Random Forest","rf"),
                      ("XGBoost","xgb"),("SVM","svm"),("KNN","knn")]:
        m = mblock.get(key, {})
        def g(k,m=m): v=m.get(k,0); return round(v*100 if v<1 else v, 2)
        rows.append({"Model":name,"Accuracy":g("accuracy"),"Precision":g("precision"),
                     "Recall":g("recall"),"F1":g("f1")})
    df_c = pd.DataFrame(rows)
    fig = go.Figure()
    for metric, color in zip(["Accuracy","Precision","Recall","F1"],
                              ["#00E676","#00BCD4","#FF9100","#9C27B0"]):
        fig.add_trace(go.Bar(name=metric, x=df_c["Model"], y=df_c[metric],
                             marker_color=color,
                             text=df_c[metric].apply(lambda x: f"{x:.1f}%"),
                             textposition="outside", textfont_color="#E8EAF0"))
    fig.update_layout(title="Model Comparison", barmode="group", **DARK,
                      xaxis_color="#90A4AE",
                      yaxis=dict(color="#90A4AE",gridcolor="#1A3060",range=[0,108]),
                      legend=dict(font_color="#E8EAF0"))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df_c.set_index("Model"), use_container_width=True)
    st.markdown("---")
    c1,c2,c3 = st.columns(3)
    c1.metric("Train Samples", f"{mets.get('train_samples',0):,}")
    c2.metric("Test Samples",  f"{mets.get('test_samples',0):,}")
    c3.metric("Classes",       len(mets.get("classes",[])))
    st.write("**Classes:** " + " · ".join(mets.get("classes",[])))


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: THREAT INTEL
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Threat Intel":
    st.title("🔍 Threat Intelligence Lookup")
    ip = st.text_input("Enter IP Address","",placeholder="192.168.100.4")
    if st.button("🔍 Lookup") and ip:
        r = api(f"/api/threat_intel/{ip.strip()}", {}) or {}
        if r.get("malicious"):
            st.error(f"⚠️ MALICIOUS — {ip}")
            c1,c2,c3 = st.columns(3)
            c1.metric("Reputation", r.get("reputation","—"))
            c2.metric("Country",    r.get("country","—"))
            c3.metric("ASN",        r.get("asn","—"))
        else:
            st.success(f"✅ CLEAN — {ip}")
    st.markdown("---")
    df_m = pd.DataFrame(["192.168.100.4","172.16.254.1","10.0.0.69",
                          "203.0.113.42","198.51.100.7","192.0.2.99"], columns=["IP"])
    df_m["Status"] = "⚠️ MALICIOUS"
    st.subheader("Known Malicious IPs")
    st.dataframe(df_m, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown('<p style="color:#333;text-align:center;font-size:11px">'
            'CyberSentinel · RF+XGBoost+SVM+KNN · ADWIN Drift · CICIDS2017'
            '</p>', unsafe_allow_html=True)
