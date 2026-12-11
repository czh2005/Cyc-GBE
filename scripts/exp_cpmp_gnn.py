import os

import json, pickle, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
BUNDLE14 = ROOT / "bundle" / "20261114"
UPSTREAM = BUNDLE14 / "cpmp_assets" / "upstream"
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(BUNDLE14))
from model.transformer import make_model
import models

FOLDS = ("fold0", "fold1", "fold2")
SEEDS = (42, 2024, 2026)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CONFIG = {"d_atom": 28, "d_model": 64, "h": 64, "N": 6, "N_dense": 2, "dropout": 0.1,
          "lambda_attention": 0.1, "lambda_distance": 0.6, "leaky_relu_slope": 0.16,
          "dense_output_nonlinearity": "relu", "distance_matrix_kernel": "exp", "aggregation_type": "dummy_node"}
MEMORY_AREA_LIMIT = 150000

v_df = pd.read_csv(ROOT / "v_labels_4906.csv")
V_LABELS = dict(zip(v_df["entity_id"], v_df["experimental_logPapp"]))

with (BUNDLE14 / "cpmp_assets" / "CPMP" / "features.pkl").open("rb") as f:
    BANK = pickle.load(f)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def collate(ids, bank, device):
    n = max(len(bank[eid][0][0]) for eid in ids)
    feat = np.zeros((len(ids), n, 28), dtype=np.float32)
    adj = np.zeros((len(ids), n, n), dtype=np.float32)
    dist = np.zeros((len(ids), n, n), dtype=np.float32)
    for row, eid in enumerate(ids):
        (x, a, d), _ = bank[eid]
        L = len(x)
        feat[row, :L] = x
        adj[row, :L, :L] = a
        dist[row, :L, :L] = d
    return tuple(torch.from_numpy(x).to(device) for x in (feat, adj, dist))

def microbatches(ids, bank):
    queue = [ids]
    while queue:
        part = queue.pop()
        area = len(part) * max(len(bank[e][0][0]) for e in part) ** 2
        if len(part) <= 1 or area <= MEMORY_AREA_LIMIT:
            yield part
        else:
            sz = len(part) // 2
            queue.extend([part[sz:], part[:sz]])

def cpmp_pred(model, ids, bank, device):
    x, a, d = collate(ids, bank, device)
    mask = torch.sum(torch.abs(x), dim=-1) != 0
    return model(x, mask, a, d, None).reshape(-1)

def cpmp_infer(model, ids, bank, device):
    model.eval()
    out = {}
    with torch.inference_mode():
        for i in range(0, len(ids), 32):
            for part in microbatches(ids[i:i+32], bank):
                vals = cpmp_pred(model, part, bank, device).cpu().numpy()
                for eid, v in zip(part, vals):
                    out[eid] = float(v)
    return np.array([out[eid] for eid in ids], dtype=np.float32)

def metrics_from_preds(df_v):
    y = df_v["y_true"].to_numpy()
    p = df_v["y_pred"].to_numpy()
    ae = np.abs(p - y)
    se = (p - y) ** 2
    g = df_v.assign(ae=ae, se=se).groupby("group_id")
    return dict(
        mol_MAE=round(float(ae.mean()), 5),
        group_MAE=round(float(g["ae"].mean().mean()), 5),
        group_RMSE=round(float(np.sqrt(g["se"].mean().mean())), 5),
        mol_PSR07=round(float((ae <= 0.7).mean() * 100.0), 2),
        group_PSR07=round(float((g["ae"].apply(lambda s: (s <= 0.7).mean())).mean() * 100.0), 2),
    )

class DeepGNN(nn.Module):
    def __init__(self, nnode=156, nedge=14, h=128, layers=4):
        super().__init__()
        self.enc = models.GraphEncoder(nnode, nedge, h, layers)
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, 1))
    def forward(self, b):
        return self.head(self.enc(b)).flatten()

def make_graph_batch(npz, eids, eid_to_idx, device):
    nf, ef, ei = npz["node_features"], npz["edge_features"], npz["edge_index"]
    nptr, eptr = npz["node_ptr"], npz["edge_ptr"]
    nodes_l, edges_l, ei_l, g_l = [], [], [], []
    noff = 0
    for gi, eid in enumerate(eids):
        idx = eid_to_idx[eid]
        ns, ne = int(nptr[idx]), int(nptr[idx+1])
        es, ee = int(eptr[idx]), int(eptr[idx+1])
        nodes_l.append(nf[ns:ne])
        edges_l.append(ef[es:ee])
        ei_l.append(ei[:, es:ee] - ns + noff)
        g_l.append(np.full(ne - ns, gi, dtype=np.int64))
        noff += (ne - ns)
    return {
        "nodes": torch.tensor(np.concatenate(nodes_l, 0), dtype=torch.float32, device=device),
        "edges": torch.tensor(np.concatenate(edges_l, 0), dtype=torch.float32, device=device),
        "edge_index": torch.tensor(np.concatenate(ei_l, 1), dtype=torch.long, device=device),
        "graph": torch.tensor(np.concatenate(g_l, 0), dtype=torch.long, device=device),
        "n_graphs": len(eids),
    }

def main():
    t0 = time.time()
    all_preds = {"CPMP_600": [], "DeepGNN_2D": []}

    for fold in FOLDS:
        fdir = BUNDLE14 / fold
        npz = np.load(fdir / "molecular_inputs.npz")
        eids = list(npz["entity_ids"])
        eid_to_idx = {e: i for i, e in enumerate(eids)}
        roles = pd.read_csv(fdir / "roles.csv")
        dev = pd.read_csv(fdir / "development.csv")
        dev_y = dict(zip(dev["entity_id"], dev["target_value"]))
        groups = dict(zip(roles["entity_id"], roles["group_id"]))

        T_ids = sorted(roles[roles["category"].isin(["T0", "T1", "T2"])]["entity_id"].tolist())
        S_ids = sorted(roles[roles["category"] == "S"]["entity_id"].tolist())
        V_ids = sorted(roles[roles["category"] == "V"]["entity_id"].tolist())
        y_T = {e: float(dev_y[e]) for e in T_ids}
        y_S = np.array([dev_y[e] for e in S_ids], dtype=np.float32)
        y_V = np.array([V_LABELS[e] for e in V_ids], dtype=np.float32)

        for seed in SEEDS:
            print(f"[{fold} seed={seed}] running DeepGNN_2D + CPMP_600...", flush=True)
            seed_all(seed)

            # 1. DeepGNN_2D (4-layer MPNN, h=128, up to 150 epochs, patience 25)
            gnn = DeepGNN(156, 14, h=128, layers=4).to(DEVICE)
            yT_arr = np.array([y_T[e] for e in T_ids], dtype=np.float32)
            mu_y, sd_y = float(yT_arr.mean()), float(yT_arr.std())
            opt = torch.optim.AdamW(gnn.parameters(), lr=1e-3, weight_decay=1e-4)
            rng = np.random.default_rng(seed)
            best_mae, best_ep, best_st = float("inf"), 0, None
            S_batches = [make_graph_batch(npz, S_ids[i:i+128], eid_to_idx, DEVICE) for i in range(0, len(S_ids), 128)]
            V_batches = [make_graph_batch(npz, V_ids[i:i+128], eid_to_idx, DEVICE) for i in range(0, len(V_ids), 128)]
            for ep in range(1, 151):
                gnn.train()
                order = rng.permutation(len(T_ids))
                for i in range(0, len(order), 64):
                    ix = order[i:i+64]
                    bids = [T_ids[j] for j in ix]
                    bt = make_graph_batch(npz, bids, eid_to_idx, DEVICE)
                    yt = torch.tensor((yT_arr[ix] - mu_y) / sd_y, dtype=torch.float32, device=DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = ((gnn(bt) - yt) ** 2).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(gnn.parameters(), 5.0)
                    opt.step()
                gnn.eval()
                with torch.no_grad():
                    sp = np.concatenate([(gnn(b) * sd_y + mu_y).cpu().numpy() for b in S_batches])
                mae = float(np.abs(sp - y_S).mean())
                if mae < best_mae:
                    best_mae, best_ep = mae, ep
                    best_st = {k: v.detach().cpu().clone() for k, v in gnn.state_dict().items()}
                if ep - best_ep >= 25:
                    break
            gnn.load_state_dict(best_st, strict=True)
            gnn.eval()
            with torch.no_grad():
                vp_gnn = np.concatenate([(gnn(b) * sd_y + mu_y).cpu().numpy() for b in V_batches])
            print(f"  DeepGNN_2D best_ep={best_ep} S_mae={best_mae:.4f}", flush=True)
            for eid, yt, yp in zip(V_ids, y_V, vp_gnn):
                all_preds["DeepGNN_2D"].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})

            # 2. CPMP-600 (persistent Adam lr=5e-4, up to 600 epochs, S-eval every 5 ep, patience 80)
            seed_all(seed)
            cpmp = make_model(**CONFIG).to(DEVICE)
            opt_c = torch.optim.Adam(cpmp.parameters(), lr=5e-4)
            crit = nn.MSELoss(reduction="sum")
            best_c_mae, best_c_ep, best_c_st = float("inf"), 0, None
            rng_c = np.random.default_rng(seed)
            for ep in range(1, 601):
                cpmp.train()
                shuffled = [T_ids[i] for i in rng_c.permutation(len(T_ids))]
                for i in range(0, len(shuffled), 32):
                    batch = shuffled[i:i+32]
                    opt_c.zero_grad()
                    for part in microbatches(batch, BANK):
                        truth = torch.tensor([y_T[eid] for eid in part], dtype=torch.float32, device=DEVICE)
                        loss = crit(cpmp_pred(cpmp, part, BANK, DEVICE), truth)
                        loss.backward()
                    opt_c.step()
                if ep % 5 == 0 or ep == 1:
                    sp_c = cpmp_infer(cpmp, S_ids, BANK, DEVICE)
                    mae_c = float(np.abs(sp_c - y_S).mean())
                    if mae_c < best_c_mae:
                        best_c_mae, best_c_ep = mae_c, ep
                        best_c_st = {k: v.detach().cpu().clone() for k, v in cpmp.state_dict().items()}
                    if ep >= 80 and ep - best_c_ep >= 80:
                        break
            cpmp.load_state_dict(best_c_st, strict=True)
            vp_cpmp = cpmp_infer(cpmp, V_ids, BANK, DEVICE)
            print(f"  CPMP_600 best_ep={best_c_ep} (ran {ep}) S_mae={best_c_mae:.4f}", flush=True)
            for eid, yt, yp in zip(V_ids, y_V, vp_cpmp):
                all_preds["CPMP_600"].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})

    summary = {}
    pred_rows = []
    for mname, rows in all_preds.items():
        dfm = pd.DataFrame(rows)
        df_mean = dfm.groupby(["entity_id", "fold", "group_id"], as_index=False)[["y_true", "y_pred"]].mean()
        summary[mname] = metrics_from_preds(df_mean)
        dfm["method"] = mname
        pred_rows.append(dfm)
        print(f"SUMMARY {mname}: {summary[mname]}", flush=True)

    pd.concat(pred_rows, ignore_index=True).to_csv(ROOT / "results" / "cpmp600_gnn_predictions.csv", index=False)
    with open(ROOT / "results" / "cpmp600_gnn_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE CPMP600+GNN in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
