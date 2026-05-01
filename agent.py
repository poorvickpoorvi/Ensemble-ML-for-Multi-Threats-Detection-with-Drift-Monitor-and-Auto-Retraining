#!/usr/bin/env python3
"""
agent.py  —  CyberSentinel Network Monitoring Agent
====================================================
Runs on ANY device in your network (Linux / Windows / Mac).
Captures live traffic, extracts flow features, sends them to the
central CyberSentinel server for ML-based threat detection.

Like Wazuh agents — lightweight, runs in background, reports back.

Usage:
  # On the monitored device:
  sudo python3 agent.py --server http://192.168.1.100:5000 --interval 30

  # With custom interface:
  sudo python3 agent.py --server http://192.168.1.100:5000 --iface eth0

  # Install as systemd service (Linux):
  sudo python3 agent.py --install-service --server http://192.168.1.100:5000

Requirements on monitored device:
  pip install scapy requests psutil
  (sudo / root required for packet capture)
"""

import os, sys, json, time, socket, platform, argparse, threading
import signal, logging, hashlib, subprocess
from datetime import datetime
from collections import defaultdict

# ── logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [AGENT] %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("agent.log", mode="a"),
    ]
)
log = logging.getLogger("cybersentinel-agent")

# ── constants ─────────────────────────────────────────────────────────────────
VERSION        = "1.0.0"
FLAG_SYN       = 0x02
FLAG_ACK       = 0x10
FLAG_PSH       = 0x08
FLAG_FIN       = 0x01
FLAG_RST       = 0x04


# ═══════════════════════════════════════════════════════════════════════════════
# FLOW TRACKER (same logic as pcap_parser but for live capture)
# ═══════════════════════════════════════════════════════════════════════════════
class LiveFlow:
    def __init__(self, src, dst, sport, dport, proto):
        self.src   = src;  self.dst   = dst
        self.sport = sport; self.dport = dport
        self.proto = proto
        self.fwd:  list = []   # (ts, size, flags)
        self.bwd:  list = []
        self.start = None
        self.last  = None

    def add(self, ts, size, flags, is_fwd):
        if self.start is None: self.start = ts
        self.last = ts
        (self.fwd if is_fwd else self.bwd).append((ts, size, flags))

    def age(self):
        return time.time() - self.last if self.last else 0

    def to_features(self):
        all_pkts = sorted(self.fwd + self.bwd, key=lambda x: x[0])
        if not all_pkts:
            return None
        dur = max((self.last - self.start) * 1e6, 1)
        fwd_s = [p[1] for p in self.fwd]
        bwd_s = [p[1] for p in self.bwd]
        all_s = [p[1] for p in all_pkts]

        def iat(pkts):
            ts = sorted(p[0] for p in pkts)
            return [(ts[i+1]-ts[i])*1e6 for i in range(len(ts)-1)] if len(ts)>1 else [0.0]

        fi = iat(all_pkts); ffi = iat(self.fwd); bfi = iat(self.bwd)
        af = [p[2] for p in self.fwd]; abf = [p[2] for p in self.bwd]
        allf = af + abf

        def mn(x): return float(sum(x)/len(x)) if x else 0.0
        def mx(x): return float(max(x)) if x else 0.0
        def mi(x): return float(min(x)) if x else 0.0
        def sd(x):
            if len(x)<2: return 0.0
            m=mn(x); return (sum((v-m)**2 for v in x)/len(x))**0.5

        return {
            "Destination Port":              int(self.dport),
            "Flow Duration":                 dur,
            "Total Fwd Packets":             len(self.fwd),
            "Total Backward Packets":        len(self.bwd),
            "Total Length of Fwd Packets":   sum(fwd_s),
            "Total Length of Bwd Packets":   sum(bwd_s),
            "Fwd Packet Length Max":         mx(fwd_s),
            "Fwd Packet Length Min":         mi(fwd_s),
            "Fwd Packet Length Mean":        mn(fwd_s),
            "Bwd Packet Length Max":         mx(bwd_s),
            "Bwd Packet Length Mean":        mn(bwd_s),
            "Flow Bytes/s":                  sum(all_s)/dur*1e6,
            "Flow Packets/s":                len(all_pkts)/dur*1e6,
            "Flow IAT Mean":                 mn(fi),
            "Flow IAT Std":                  sd(fi),
            "Fwd IAT Mean":                  mn(ffi),
            "Bwd IAT Mean":                  mn(bfi),
            "Fwd PSH Flags":                 sum(1 for f in af  if f & FLAG_PSH),
            "SYN Flag Count":                sum(1 for f in allf if f & FLAG_SYN),
            "ACK Flag Count":                sum(1 for f in allf if f & FLAG_ACK),
        }


class FlowTracker:
    """Thread-safe live flow tracker with timeout-based expiry."""

    def __init__(self, flow_timeout=120):
        self._flows:  dict[tuple, LiveFlow] = {}
        self._lock    = threading.Lock()
        self.timeout  = flow_timeout
        self.completed: list[LiveFlow] = []

    def _key(self, src, dst, sport, dport, proto):
        a = (src, sport); b = (dst, dport)
        if a <= b: return (src, dst, sport, dport, proto)
        return (dst, src, dport, sport, proto)

    def add_packet(self, ts, src, dst, sport, dport, proto, size, flags):
        key = self._key(src, dst, sport, dport, proto)
        with self._lock:
            if key not in self._flows:
                self._flows[key] = LiveFlow(src, dst, sport, dport, proto)
            flow = self._flows[key]
            is_fwd = (src == flow.src)
            flow.add(ts, size, flags, is_fwd)
            # Expire finished TCP flows (FIN/RST)
            if flags & (FLAG_FIN | FLAG_RST):
                self.completed.append(self._flows.pop(key))

    def expire_old(self):
        """Move timed-out flows to completed list. Returns count expired."""
        now = time.time()
        expired = []
        with self._lock:
            for key, flow in list(self._flows.items()):
                if flow.age() > self.timeout:
                    expired.append(key)
            for key in expired:
                self.completed.append(self._flows.pop(key))
        return len(expired)

    def drain_completed(self) -> list[LiveFlow]:
        with self._lock:
            out = self.completed[:]
            self.completed.clear()
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT
# ═══════════════════════════════════════════════════════════════════════════════
class CyberSentinelAgent:

    def __init__(self, server_url: str, iface: str = None,
                 interval: int = 30, agent_id: str = None,
                 alert_only: bool = False):
        self.server     = server_url.rstrip("/")
        self.iface      = iface
        self.interval   = interval
        self.agent_id   = agent_id or self._make_id()
        self.alert_only = alert_only
        self.hostname   = socket.gethostname()
        self.os         = platform.system()
        self.tracker    = FlowTracker(flow_timeout=interval * 2)
        self._running   = False
        self._sniffer   = None
        self._stats     = {
            "flows_sent": 0, "alerts": 0,
            "errors": 0, "started_at": datetime.utcnow().isoformat()
        }
        log.info(f"Agent {self.agent_id} initialised  host={self.hostname}  server={self.server}")

    def _make_id(self):
        hw = socket.gethostname() + str(os.getpid())
        return "agent-" + hashlib.md5(hw.encode()).hexdigest()[:8]

    # ── packet sniffer callback ───────────────────────────────────────────────
    def _handle_packet(self, pkt):
        try:
            from scapy.all import IP, IPv6, TCP, UDP
            if IP in pkt:
                src, dst = pkt[IP].src, pkt[IP].dst
                proto_n  = pkt[IP].proto
            elif IPv6 in pkt:
                src, dst = pkt[IPv6].src, pkt[IPv6].dst
                proto_n  = pkt[IPv6].nh
            else:
                return

            proto = "TCP" if proto_n==6 else ("UDP" if proto_n==17 else str(proto_n))
            ts    = float(pkt.time)
            sport = dport = flags = 0
            size  = len(pkt)

            if TCP in pkt:
                sport = int(pkt[TCP].sport)
                dport = int(pkt[TCP].dport)
                flags = int(pkt[TCP].flags)
                size  = len(pkt[TCP].payload)
            elif UDP in pkt:
                sport = int(pkt[UDP].sport)
                dport = int(pkt[UDP].dport)
                size  = len(pkt[UDP].payload)

            self.tracker.add_packet(ts, src, dst, sport, dport, proto, size, flags)
        except Exception:
            pass  # never crash on packet parse error

    # ── report sender ─────────────────────────────────────────────────────────
    def _send_flows(self, flows: list[LiveFlow]):
        if not flows:
            return
        import requests as req

        feature_list = []
        meta_list    = []
        for flow in flows:
            feat = flow.to_features()
            if feat is None:
                continue
            meta_list.append({
                "src_ip":   flow.src,   "dst_ip":  flow.dst,
                "src_port": flow.sport, "dst_port":flow.dport,
                "protocol": flow.proto,
            })
            feature_list.append(feat)

        if not feature_list:
            return

        payload = {
            "agent_id":  self.agent_id,
            "hostname":  self.hostname,
            "os":        self.os,
            "ts":        datetime.utcnow().isoformat(),
            "flows":     feature_list,
            "meta":      meta_list,
        }

        try:
            r = req.post(
                f"{self.server}/api/agent/report",
                json=payload, timeout=15)
            r.raise_for_status()
            result = r.json()

            n_alerts = result.get("alerts", 0)
            self._stats["flows_sent"] += len(feature_list)
            self._stats["alerts"]     += n_alerts

            if n_alerts > 0:
                log.warning(f"🚨 {n_alerts} THREATS detected from {self.hostname}!")
                for alert in result.get("alert_details", []):
                    log.warning(
                        f"   {alert.get('label','?')} "
                        f"({alert.get('confidence','?'):.1f}%)  "
                        f"Severity={alert.get('severity','?')}  "
                        f"{alert.get('src_ip','?')} → {alert.get('dst_ip','?')}"
                    )
            else:
                log.info(f"✓ {len(feature_list)} flows sent — all clean")

        except Exception as e:
            self._stats["errors"] += 1
            log.error(f"Failed to send report: {e}")

    # ── heartbeat ─────────────────────────────────────────────────────────────
    def _heartbeat(self):
        import requests as req
        try:
            req.post(f"{self.server}/api/agent/heartbeat", json={
                "agent_id": self.agent_id,
                "hostname": self.hostname,
                "os":       self.os,
                "version":  VERSION,
                "stats":    self._stats,
                "ts":       datetime.utcnow().isoformat(),
            }, timeout=5)
        except Exception:
            pass

    # ── periodic report loop ──────────────────────────────────────────────────
    def _report_loop(self):
        while self._running:
            time.sleep(self.interval)
            if not self._running:
                break
            self.tracker.expire_old()
            flows = self.tracker.drain_completed()
            if flows:
                self._send_flows(flows)
            self._heartbeat()

    # ── start / stop ─────────────────────────────────────────────────────────
    def start(self):
        try:
            from scapy.all import sniff, conf
        except ImportError:
            log.error("scapy not installed. Run: pip install scapy")
            sys.exit(1)

        if os.geteuid() != 0 if hasattr(os, "geteuid") else False:
            log.warning("Not running as root — packet capture may fail")

        self._running = True
        log.info(f"Starting capture on iface={self.iface or 'default'}  "
                 f"report every {self.interval}s")

        # Register as agent with server
        self._heartbeat()

        # Start report loop in background thread
        t = threading.Thread(target=self._report_loop, daemon=True)
        t.start()

        # Handle Ctrl+C gracefully
        def _stop(sig, frame):
            log.info("Stopping agent …")
            self._running = False
            sys.exit(0)
        signal.signal(signal.SIGINT,  _stop)
        signal.signal(signal.SIGTERM, _stop)

        log.info("🛡️  CyberSentinel Agent running. Press Ctrl+C to stop.")
        # Blocking sniff (main thread)
        from scapy.all import sniff
        sniff(
            iface=self.iface,
            prn=self._handle_packet,
            store=False,          # don't keep packets in memory
            stop_filter=lambda _: not self._running,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEMD SERVICE INSTALLER
# ═══════════════════════════════════════════════════════════════════════════════
SYSTEMD_UNIT = """[Unit]
Description=CyberSentinel Network Monitoring Agent
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory={workdir}
ExecStart={python} {script} --server {server} --interval {interval}
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
"""

def install_service(server, interval):
    if platform.system() != "Linux":
        print("Systemd service install only supported on Linux.")
        sys.exit(1)
    workdir = os.path.dirname(os.path.abspath(__file__))
    script  = os.path.abspath(__file__)
    python  = sys.executable
    unit    = SYSTEMD_UNIT.format(
        workdir=workdir, python=python,
        script=script, server=server, interval=interval)
    path = "/etc/systemd/system/cybersentinel-agent.service"
    with open(path, "w") as f:
        f.write(unit)
    subprocess.run(["systemctl", "daemon-reload"])
    subprocess.run(["systemctl", "enable", "cybersentinel-agent"])
    subprocess.run(["systemctl", "start",  "cybersentinel-agent"])
    print(f"✅ Service installed and started.")
    print(f"   Check status: systemctl status cybersentinel-agent")
    print(f"   View logs:    journalctl -u cybersentinel-agent -f")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CyberSentinel Network Monitoring Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  sudo python3 agent.py --server http://192.168.1.100:5000
  sudo python3 agent.py --server http://192.168.1.100:5000 --iface wlan0 --interval 60
  sudo python3 agent.py --server http://192.168.1.100:5000 --install-service
        """
    )
    parser.add_argument("--server",  required=True,
                        help="CyberSentinel server URL  e.g. http://192.168.1.100:5000")
    parser.add_argument("--iface",   default=None,
                        help="Network interface to capture (default: auto)")
    parser.add_argument("--interval",type=int, default=30,
                        help="Seconds between reports (default: 30)")
    parser.add_argument("--agent-id",default=None,
                        help="Custom agent ID (default: auto-generated)")
    parser.add_argument("--install-service", action="store_true",
                        help="Install as systemd service (Linux only, requires root)")
    parser.add_argument("--alert-only", action="store_true",
                        help="Only report flows classified as attacks")
    args = parser.parse_args()

    if args.install_service:
        install_service(args.server, args.interval)
        sys.exit(0)

    agent = CyberSentinelAgent(
        server_url = args.server,
        iface      = args.iface,
        interval   = args.interval,
        agent_id   = args.agent_id,
        alert_only = args.alert_only,
    )
    agent.start()
