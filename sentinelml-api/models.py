"""SentinelML inference engine. The layer names match the real training code (common.py),
so the exported state dicts load directly. No torch-geometric needed: GraphSAGE is re-implemented."""
import json, math, os
import torch, torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, n_feat=10, hid=32):
        super().__init__()
        self.enc = nn.LSTM(n_feat, hid, batch_first=True)
        self.dec = nn.LSTM(hid, hid, batch_first=True)
        self.out = nn.Linear(hid, n_feat)
    def forward(self, x):
        _, (h, _) = self.enc(x)
        rep = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        d, _ = self.dec(rep)
        return self.out(d)

class SAGEConv(nn.Module):
    """Same maths as torch_geometric.nn.SAGEConv (mean aggregation): W_l * mean(neighbours) + W_r * x"""
    def __init__(self, n_in, n_out):
        super().__init__()
        self.lin_l = nn.Linear(n_in, n_out, bias=True)
        self.lin_r = nn.Linear(n_in, n_out, bias=False)
    def forward(self, x, edge_index):
        src, dst = edge_index
        agg = torch.zeros_like(x).index_add_(0, dst, x[src])
        deg = torch.zeros(x.size(0)).index_add_(0, dst, torch.ones(dst.size(0))).clamp(min=1)
        return self.lin_l(agg / deg.unsqueeze(1)) + self.lin_r(x)

class GNN(nn.Module):
    def __init__(self, n_in=11, hid=32):
        super().__init__()
        self.c1, self.c2, self.fc = SAGEConv(n_in, hid), SAGEConv(hid, hid), nn.Linear(hid, 2)
    def forward(self, x, edge_index):
        x = torch.relu(self.c1(x, edge_index))
        x = torch.relu(self.c2(x, edge_index))
        return self.fc(x)

def level_name(r):
    return "Normal" if r <= 30 else "Monitored" if r <= 60 else "Restricted" if r <= 80 else "Isolated"

class SentinelMLEngine:
    def __init__(self, art_dir):
        s = json.load(open(os.path.join(art_dir, "preprocessing_stats.json")))
        self.s, self.features, self.seq_len = s, s["features"], s["seq_len"]
        self.hosts, self.nodes = list(s["hosts"]), s["gnn"]["nodes"]
        self.mean = {h: torch.tensor(v["mean"]) for h, v in s["hosts"].items()}
        self.std = {h: torch.tensor(v["std"]) for h, v in s["hosts"].items()}
        self.q99 = s["lstm"]["q99_mse"]
        w = s["fusion"]["weights"]; self.w = (w["lstm"], w["gnn"], w["auth"], w["traffic"])
        self.lstm = LSTMAutoencoder(); self.lstm.load_state_dict(torch.load(os.path.join(art_dir, "lstm_autoencoder.pt"), weights_only=True)); self.lstm.eval()
        self.gnn = GNN(); self.gnn.load_state_dict(torch.load(os.path.join(art_dir, "graphsage.pt"), weights_only=True)); self.gnn.eval()

    def z(self, host, rows):
        x = torch.log1p(torch.tensor(rows, dtype=torch.float32))
        return torch.clamp((x - self.mean[host]) / self.std[host], -10, 10)

    def score_host(self, host, sequence, window, edges, previous_risk=None):
        """sequence: last 12 raw windows of `host` (12x10). window: {host: 10 raw values} for the current window of every host.
        edges: [{src, dst, flows}] observed in the current window. previous_risk: optional, for the same light smoothing as training."""
        with torch.no_grad():
            zs = self.z(host, sequence)                                     # 12 x 10
            rec = self.lstm(zs.unsqueeze(0))
            mse = float(((rec - zs.unsqueeze(0)) ** 2)[:, -3:, :].mean())
            r = mse / self.q99; lstm_risk = 100 * r / (r + 4)
            # graph for this window
            x = torch.zeros(len(self.nodes), len(self.features) + 1); x[self.nodes.index("server"), -1] = 1.0
            for h, vals in window.items():
                x[self.nodes.index(h), :-1] = self.z(h, [vals])[0]
            src, dst = [], []
            for e in edges:
                if e["flows"] >= 2 and e["src"] in self.nodes and e["dst"] in self.nodes:
                    a, b = self.nodes.index(e["src"]), self.nodes.index(e["dst"]); src += [a, b]; dst += [b, a]
            ei = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2, 0), dtype=torch.long)
            gnn_risk = 100 * float(torch.softmax(self.gnn(x, ei), 1)[self.nodes.index(host), 1])
            zc = zs[-1]; fi = self.features.index
            auth = 100 * min(max(float(zc[fi("failed_auth")]) / 8, 0), 1)
            traffic = 100 * min(max(float(zc[fi("conn_freq")]) / 8, 0), 1)
        raw = self.w[0] * lstm_risk + self.w[1] * gnn_risk + self.w[2] * auth + self.w[3] * traffic
        fused = raw if previous_risk is None else 0.4 * previous_risk + 0.6 * raw
        dev = [(self.features[i], float(zc[i])) for i in range(len(self.features))]
        tot = sum(abs(v) for _, v in dev) or 1.0
        drivers = sorted(({"feature": f, "z_score": round(v, 2), "share_pct": round(100 * abs(v) / tot, 1)} for f, v in dev),
                         key=lambda d: -d["share_pct"])[:5]
        return {"host": host, "lstm_mse": round(mse, 4), "lstm_risk": round(lstm_risk, 2), "gnn_risk": round(gnn_risk, 2),
                "auth_risk": round(auth, 2), "traffic_risk": round(traffic, 2), "fused_risk_raw": round(raw, 2),
                "fused_risk": round(fused, 2), "status": level_name(fused),
                "top_drivers": drivers, "drivers_note": "share of the total feature deviation (z-scores); not SHAP",
                "inference_source": "pytorch_live"}
