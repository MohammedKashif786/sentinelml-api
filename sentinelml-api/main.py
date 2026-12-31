from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse
import csv, os
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from models import SentinelMLEngine, level_name

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")

engine = SentinelMLEngine(ART)
import time
from collections import deque

START_TIME = time.time()
METRICS = {
    "total_predictions": 0,
    "last_host": None,
    "last_risk": None,
    "last_source": None,
    "last_prediction_at": None,
    "recent_latencies_ms": deque(maxlen=50),
}

app = FastAPI(title="SentinelML API", version="1.0", docs_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://sentinel-sentinelml-site.vercel.app",
        "http://localhost:3000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8000",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)

def read_csv(name):
    with open(os.path.join(ART, name), newline="") as f:
        return list(csv.DictReader(f))

class Edge(BaseModel):
    src: str; dst: str; flows: int = Field(ge=0)

class PredictIn(BaseModel):
    host: str
    sequence: List[List[float]] = Field(description="the host's last 12 windows, each with the 10 raw features in the order given by /health")
    window: Dict[str, List[float]] = Field(description="current window: {host: 10 raw features} for every host you have")
    edges: List[Edge] = []
    previous_risk: Optional[float] = Field(default=None, ge=0, le=100)
    @field_validator("sequence")
    @classmethod
    def check_seq(cls, v):
        if len(v) != 12 or any(len(r) != 10 for r in v): raise ValueError("sequence must be 12 windows x 10 features")
        return v
    @field_validator("window")
    @classmethod
    def check_win(cls, v):
        if any(len(r) != 10 for r in v.values()): raise ValueError("every window entry needs 10 features")
        return v

class PolicyIn(BaseModel):
    monitor_above: float = Field(30, ge=0, le=100); restrict_above: float = Field(60, ge=0, le=100); isolate_above: float = Field(80, ge=0, le=100)
    host: str = "h4"

@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title="SentinelML API — Interactive Docs",
        swagger_css_url="https://cdn.jsdelivr.net/gh/Itz-fork/Fastapi-Swagger-UI-Dark/assets/swagger_ui_dark.min.css",
    )

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root_dashboard():
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>SentinelML — Live PyTorch Inference API</title>
  <style>
    :root { color-scheme: dark; }
    body {
      margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
      background: #070d19; color: #e2e8f0; min-height: 100vh;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }
    .card {
      width: 100%; max-width: 780px; background: #0f172a;
      border: 1px solid #1e293b; border-radius: 16px; padding: 28px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.45);
    }
    .top { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
    .brand { font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
    .brand span { color: #38bdf8; }
    .pill {
      display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px;
      border-radius: 999px; font-size: 13px; font-weight: 600;
      background: rgba(16,185,129,0.12); color: #34d399; border: 1px solid rgba(16,185,129,0.35);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: #34d399; box-shadow: 0 0 8px #34d399; }
    .sub { color: #94a3b8; font-size: 14px; margin: 10px 0 22px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 22px; }
    .stat { background: #0b1220; border: 1px solid #1e293b; border-radius: 10px; padding: 12px 14px; }
    .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #64748b; }
    .val { font-size: 15px; font-weight: 600; margin-top: 4px; color: #f8fafc; }
    .actions { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 18px; }
    button, a.btn {
      padding: 10px 16px; border-radius: 10px; font-size: 14px; font-weight: 600;
      cursor: pointer; text-decoration: none; border: 1px solid #1e293b;
      background: #1e293b; color: #f8fafc; transition: 0.15s;
    }
    button.primary { background: #0284c7; border-color: #38bdf8; }
    button.primary:hover { background: #0369a1; }
    a.btn:hover { background: #334155; }
    pre {
      margin: 0; background: #050a14; border: 1px solid #1e293b; border-radius: 10px;
      padding: 14px; font-size: 12.5px; line-height: 1.5; color: #7dd3fc;
      max-height: 300px; overflow: auto;
    }
  </style>
</head>
<body>
  <div class="card">
    <div class="top">
      <div class="brand">Sentinel<span>ML</span> Inference API</div>
      <div class="pill"><span class="dot"></span>PyTorch Live on Render</div>
    </div>
    <p class="sub">Real-time endpoint risk scoring powered by trained PyTorch LSTM Autoencoder &amp; GraphSAGE models.</p>

    <div class="grid">
      <div class="stat"><div class="label">Models Loaded</div><div class="val">LSTM + GraphSAGE</div></div>
      <div class="stat"><div class="label">Monitored Hosts</div><div class="val" id="hosts">Loading...</div></div>
      <div class="stat"><div class="label">Fusion Weights</div><div class="val" id="weights">0.35 / 0.35 / 0.15 / 0.15</div></div>
      <div class="stat"><div class="label">Last Latency</div><div class="val" id="latency">—</div></div>
    </div>

    <div class="actions">
      <button class="primary" onclick="runTest()">Run Live h4 Attack Test (POST /predict)</button>
      <a class="btn" href="/docs">Dark Swagger Docs</a>
      <a class="btn" href="/health" target="_blank">Raw /health JSON</a>
      <a class="btn" href="https://sentinel-sentinelml-site.vercel.app/" target="_blank">Open Dashboard ↗</a>
    </div>

    <pre id="out">Checking /health...</pre>
  </div>

  <script>
    async function loadHealth() {
      const t0 = performance.now();
      const r = await fetch("/health");
      const data = await r.json();
      document.getElementById("latency").textContent = Math.round(performance.now() - t0) + " ms";
      document.getElementById("hosts").textContent = (data.hosts || []).join(", ");
      document.getElementById("out").textContent = JSON.stringify(data, null, 2);
    }
    async function runTest() {
      const out = document.getElementById("out");
      out.textContent = "Running live PyTorch inference on h4...";
      const payload = {
        host: "h4",
        sequence: [
          [1068.7,930.8,773951,784547.8,25.6,3.9,2,0,2,0],
          [943.8,923.5,663027.1,755450.1,25.7,3.9,2,0,1,0],
          [1010.2,915.4,710200,760100,24.8,4.0,2,0,1,0],
          [990.5,905.1,695000,748000,25.1,3.8,2,0,2,0],
          [1025,940,720000,770000,26.0,3.9,2,0,1,0],
          [1005,918,705000,752000,25.3,3.9,2,0,1,0],
          [8500,4200,9500000,3200000,240,1.1,6,4,15,11],
          [8700,4300,9800000,3300000,245,1.0,6,4,16,12],
          [8900,4400,10100000,3400000,252,1.0,7,5,18,13],
          [9100,4500,10400000,3500000,260,0.9,7,5,19,14],
          [9200,4550,10600000,3550000,265,0.9,7,5,20,15],
          [9300,4600,10800000,3600000,270,0.9,7,5,20,15]
        ],
        window: {
          h1: [893.4,874.4,580556.8,590099.3,22.7,3.5,3,0,2,1],
          h2: [1179.6,1114.4,631113.2,697964.5,27.3,3.6,2,0,1,0],
          h3: [664.7,661.5,518348.3,609724.4,15.7,6.4,2,0,1,0],
          h4: [9300,4600,10800000,3600000,270,0.9,7,5,20,15],
          h5: [648.8,613.2,334045,381265.9,15.2,5.4,2,0,0,0]
        },
        edges: [],
        previous_risk: 10
      };
      const t0 = performance.now();
      const r = await fetch("/predict", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
      });
      const data = await r.json();
      document.getElementById("latency").textContent = Math.round(performance.now() - t0) + " ms";
      out.textContent = JSON.stringify(data, null, 2);
    }
    loadHealth();
  </script>
</body>
</html>"""

@app.get("/health")
def health():
    return {
        "status": "ok",
        "hosts": engine.hosts,
        "features": engine.features,
        "seq_len": engine.seq_len,
        "lstm_q99_mse": engine.q99,
        "weights": engine.s["fusion"]["weights"],
    }

@app.get("/metrics")
def metrics():
    lats = list(METRICS["recent_latencies_ms"])
    avg_ms = round(sum(lats) / len(lats), 1) if lats else None
    return {
        "uptime_sec": round(time.time() - START_TIME, 1),
        "total_predictions": METRICS["total_predictions"],
        "avg_inference_ms": avg_ms,
        "last_host": METRICS["last_host"],
        "last_risk": METRICS["last_risk"],
        "last_source": METRICS["last_source"],
        "last_prediction_at": METRICS["last_prediction_at"],
    }

@app.post("/predict")
def predict(p: PredictIn):
    if p.host not in engine.hosts: raise HTTPException(422, f"unknown host {p.host}; use one of {engine.hosts}")
    bad = [h for h in p.window if h not in engine.hosts]
    if bad: raise HTTPException(422, f"unknown hosts in window: {bad}")
    t0 = time.perf_counter()
    res = engine.score_host(p.host, p.sequence, p.window, [e.model_dump() for e in p.edges], p.previous_risk)
    ms = (time.perf_counter() - t0) * 1000
    METRICS["total_predictions"] += 1
    METRICS["last_host"] = p.host
    METRICS["last_risk"] = res.get("risk") if isinstance(res, dict) else None
    METRICS["last_source"] = res.get("inference_source") if isinstance(res, dict) else None
    METRICS["last_prediction_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    METRICS["recent_latencies_ms"].append(ms)
    return res

@app.get("/replay")
def replay(host: Optional[str] = None, t_min: int = Query(0), t_max: int = Query(10**9)):
    """Recorded scores of the trained models for windows around the h4 attack (from the evaluation run)."""
    rows = [r for r in read_csv("sample_test_windows.csv") if t_min <= int(r["t"]) <= t_max and (host is None or r["host"] == host)]
    keep = ["t", "host", "conn_freq", "lstm_risk", "gnn_risk", "auth_risk", "traffic_risk", "risk", "level", "status", "label"]
    edges = [r for r in read_csv("sample_test_edges.csv") if t_min <= int(r["t"]) <= t_max]
    return {"windows": [{k: r[k] for k in keep} for r in rows], "edges": edges, "note": "recorded output of the trained models, not recomputed"}

@app.post("/policy/dry-run")
def dry_run(p: PolicyIn):
    """Re-applies new thresholds to the recorded risk of one host and reports when each response would first trigger."""
    if not (p.monitor_above <= p.restrict_above <= p.isolate_above): raise HTTPException(422, "need monitor_above <= restrict_above <= isolate_above")
    rows = sorted((r for r in read_csv("sample_test_windows.csv") if r["host"] == p.host), key=lambda r: int(r["t"]))
    if not rows: raise HTTPException(404, "host not in replay sample")
    first, counts = {}, {"Normal": 0, "Monitored": 0, "Restricted": 0, "Isolated": 0}
    for r in rows:
        risk = float(r["risk"]); t = int(r["t"])
        lvl = "Isolated" if risk > p.isolate_above else "Restricted" if risk > p.restrict_above else "Monitored" if risk > p.monitor_above else "Normal"
        counts[lvl] += 1; first.setdefault(lvl, t)
    return {
        "host": p.host,
        "windows": len(rows),
        "first_window_at_level": first,
        "windows_per_level": counts,
        "note": "uses the recorded fused risk; state hysteresis (6 calm windows) is not applied here",
    }
