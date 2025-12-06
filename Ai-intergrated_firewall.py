"""
AI Firewall with Gradio Dashboard (single-file)

Features:
- Packet capture (Scapy)
- Feature extraction
- ML scoring (loads model.pkl)
- Ollama LLM explanations
- iptables blocking
- FastAPI endpoint for ingestion (internal use)
- Gradio dashboard showing live traffic, alerts and blocked IPs

Run:
    python ai_firewall_with_gradio.py

Requirements:
    pip install scapy fastapi uvicorn joblib ollama gradio pandas requests
    sudo apt install iptables   # if you intend to use iptables blocking
"""

import threading, time, subprocess, traceback
from scapy.all import sniff, IP, TCP
import joblib, numpy as np, ollama, requests, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import gradio as gr

# -----------------------------
# Config
# -----------------------------
WINDOW = 5                 # seconds per window
MODEL_PATH = "model.pkl"   # pre-trained model (IsolationForest etc.)
LLM_MODEL = "gemma2:2b"    # change to model you pulled into Ollama
GRADIO_PORT = 7860
API_HOST = "127.0.0.1"
API_PORT = 8000

# -----------------------------
# Global state (thread-safe-ish)
# -----------------------------
packet_buffer = []
packet_lock = threading.Lock()

alerts = []         # list of dicts: {ts, score, anomaly, llm, src_ip}
alerts_lock = threading.Lock()

blocked_ips = set()
blocked_lock = threading.Lock()

# -----------------------------
# Load ML model
# -----------------------------
try:
    model = joblib.load(MODEL_PATH)
    print("Loaded ML model:", MODEL_PATH)
except Exception as e:
    print("Failed to load model.pkl. Make sure you trained and placed it here.")
    raise

# -----------------------------
# Utilities: feature extraction
# -----------------------------
def extract_features_from_samples(samples):
    """Return 1xN feature array consistent with training."""
    cnt = len(samples)
    total_bytes = sum(s["len"] for s in samples) if cnt else 0
    unique_dst = len(set(s["dst"] for s in samples)) if cnt else 0
    syn_count = sum(1 for s in samples if s.get("flags") == "SYN")
    avg_ttl = sum(s["ttl"] for s in samples)/cnt if cnt else 0
    # shape (1,5)
    return np.array([[cnt, total_bytes, unique_dst, syn_count, avg_ttl]])

# -----------------------------
# Blocking logic
# -----------------------------
def block_ip(ip):
    """Block an IP using iptables. Idempotent-ish; adds DROP rule."""
    with blocked_lock:
        if ip in blocked_ips:
            return False
        blocked_ips.add(ip)
    try:
        subprocess.run(["sudo", "iptables", "-I", "INPUT", "-s", ip, "-j", "DROP"], check=False)
        print(f"[FIREWALL] Blocked {ip}")
        return True
    except Exception as e:
        print("Error blocking IP:", e)
        return False

# -----------------------------
# Ollama integration
# -----------------------------
def ask_ollama_for_explanation(sample_info, score):
    prompt = f"""
You are a cybersecurity assistant. Given the following aggregated network window, decide the most likely issue.

Features:
- Packet Count: {sample_info['count']}
- Total Bytes: {sample_info['bytes']}
- Unique Destinations: {sample_info['unique_dst']}
- SYN Count: {sample_info['syn']}
- Avg TTL: {sample_info['ttl']}

Model score: {score}

Write:
1) Short diagnosis (one line) e.g. "Likely scan / DDoS / ransomware activity"
2) Severity: Low/Medium/High
3) 3 next steps for SOC or firewall to take (concise list).
"""
    try:
        resp = ollama.generate(model=LLM_MODEL, prompt=prompt)
        return resp.get("response", "").strip()
    except Exception as e:
        return f"Ollama error: {e}"

# -----------------------------
# Central processing for a window
# -----------------------------
def process_window(samples):
    """Run feature extraction, ML scoring, optionally ask Ollama and block."""
    if not samples:
        return None

    feats = extract_features_from_samples(samples)
    try:
        score = float(model.decision_function(feats)[0])
        is_anom = int(model.predict(feats)[0]) == -1
    except Exception as e:
        print("Model prediction error:", e)
        return None

    # prepare summary
    summary = {
        "count": len(samples),
        "bytes": sum(s["len"] for s in samples),
        "unique_dst": len(set(s["dst"] for s in samples)),
        "syn": sum(1 for s in samples if s.get("flags") == "SYN"),
        "ttl": sum(s["ttl"] for s in samples)/len(samples) if len(samples)>0 else 0
    }

    llm_text = None
    action = None
    if is_anom:
        llm_text = ask_ollama_for_explanation(summary, score)

        # Example auto-block policy threshold (tune for your env)
        if score < -0.4:
            src_ip = samples[0]["src"]
            blocked = block_ip(src_ip)
            action = f"blocked {src_ip}" if blocked else f"block_failed {src_ip}"

    # record alert
    with alerts_lock:
        alerts.insert(0, {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "score": score,
            "anomaly": bool(is_anom),
            "llm": llm_text,
            "action": action,
            "src": samples[0]["src"] if samples else None,
            "summary": summary
        })
        # keep alerts list bounded
        if len(alerts) > 200:
            alerts.pop()

    return {"score": score, "anomaly": is_anom, "llm": llm_text, "action": action}

# -----------------------------
# FastAPI (internal)
# -----------------------------
app = FastAPI()

class WindowModel(BaseModel):
    window: int
    samples: list

@app.post("/score")
def score_endpoint(w: WindowModel):
    # re-use process_window
    res = process_window(w.samples)
    return res or {"detail":"no data"}

@app.get("/traffic")
def get_traffic():
    with packet_lock:
        # return a copy of last 500 packets
        return {"traffic": packet_buffer[-500:]}

@app.get("/alerts")
def get_alerts():
    with alerts_lock:
        return {"alerts": alerts}

@app.get("/blocked")
def get_blocked():
    with blocked_lock:
        return {"blocked": list(blocked_ips)}

# -----------------------------
# Packet capture
# -----------------------------
def packet_handler(pkt):
    if IP not in pkt:
        return
    try:
        flags = None
        if TCP in pkt:
            # check SYN
            if pkt[TCP].flags & 0x02:
                flags = "SYN"
        sample = {
            "src": pkt[IP].src,
            "dst": pkt[IP].dst,
            "len": len(pkt),
            "ttl": pkt[IP].ttl,
            "flags": flags
        }
        with packet_lock:
            packet_buffer.append(sample)
            # keep buffer bounded
            if len(packet_buffer) > 5000:
                packet_buffer.pop(0)
    except Exception as e:
        print("packet parse error:", e)

def window_aggregator_loop():
    """Every WINDOW seconds take batch and process it (no external HTTP)."""
    while True:
        time.sleep(WINDOW)
        with packet_lock:
            if not packet_buffer:
                continue
            # copy current buffer as window; for more advanced logic use sliding windows
            batch = packet_buffer.copy()
            packet_buffer.clear()
        try:
            process_window(batch)
        except Exception as e:
            print("window processing error:", e)
            traceback.print_exc()

# -----------------------------
# Gradio dashboard
# -----------------------------
def make_gradio_ui():
    with gr.Blocks(title="AI Firewall Dashboard") as demo:
        gr.Markdown("## AI Firewall — Live Traffic & Alerts")
        with gr.Row():
            with gr.Column(scale=3):
                traffic_table = gr.Dataframe(headers=["src","dst","len","ttl","flags"],
                                             label="Last packets (live)",
                                             interactive=False)
                refresh_interval = gr.Slider(minimum=1, maximum=10, step=1, value=2, label="Refresh interval (s)")
            with gr.Column(scale=2):
                alerts_box = gr.HTML("<b>Recent Alerts</b>")
                llm_output = gr.Textbox(label="Latest Ollama Explanation", interactive=False)
                blocked_list = gr.Textbox(label="Blocked IPs", interactive=False)
        # interval to call refresh
        def refresh(interval_sec):
            # traffic snapshot
            with packet_lock:
                snap = packet_buffer[-200:]
            df = pd.DataFrame(snap)
            if df.empty:
                df = pd.DataFrame(columns=["src","dst","len","ttl","flags"])

            # alerts
            with alerts_lock:
                recent = alerts[:10]
            html_alerts = "<ul>"
            for a in recent:
                html_alerts += f"<li><b>{a['ts']}</b> — score: {a['score']:.3f} — anomaly: {a['anomaly']} — src: {a.get('src')} <br/>Action: {a.get('action')}<br/>{(a['llm'] or '')[:300]}</li>"
            html_alerts += "</ul>"

            latest_llm = recent[0]['llm'] if recent and recent[0].get('llm') else ""
            with blocked_lock:
                bl = "\n".join(sorted(blocked_ips)) if blocked_ips else "No blocked IPs"
            return df, html_alerts, latest_llm, bl

        # make an Interval component to refresh
        interval = gr.Interval(fn=refresh, inputs=[refresh_interval], outputs=[traffic_table, alerts_box, llm_output, blocked_list], every=2)

    return demo

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    print("Starting AI Firewall with Gradio...")
    # Start FastAPI (uvicorn) in a thread
    def run_uvicorn():
        uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="warning")
    threading.Thread(target=run_uvicorn, daemon=True).start()

    # Start packet sniffer
    threading.Thread(target=lambda: sniff(prn=packet_handler, store=False), daemon=True).start()

    # Start window aggregator
    threading.Thread(target=window_aggregator_loop, daemon=True).start()

    # Launch Gradio UI
    demo = make_gradio_ui()
    demo.launch(server_name="0.0.0.0", server_port=GRADIO_PORT, show_api=False, share=False)
