import csv, os
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from models import SentinelMLEngine, level_name

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
engine = SentinelMLEngine(ART)
app = FastAPI(title="SentinelML API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["https://sentinel-sentinelml-site.vercel.app", "http://localhost:3000", "http://localhost:5500", "http://127.0.0.1:5500", "http://localhost:8000"],
                   allow_origin_regex=r"https://.*\.vercel\.app", allow_methods=["*"], allow_headers=["*"])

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

@app.get("/")
def root(): return {"service": "SentinelML API", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "hosts": engine.hosts, "features": engine.features, "seq_len": engine.seq_len,
            "lstm_q99_mse": engine.q99, "weights": engine.s["fusion"]["weights"]}

@app.post("/predict")
def predict(p: PredictIn):
    if p.host not in engine.hosts: raise HTTPException(422, f"unknown host {p.host}; use one of {engine.hosts}")
    bad = [h for h in p.window if h not in engine.hosts]
    if bad: raise HTTPException(422, f"unknown hosts in window: {bad}")
    return engine.score_host(p.host, p.sequence, p.window, [e.model_dump() for e in p.edges], p.previous_risk)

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
    return {"host": p.host, "windows": len(rows), "first_window_at_level": first, "windows_per_level": counts,
            "note": "uses the recorded fused risk; state hysteresis (6 calm windows) is not applied here"}
