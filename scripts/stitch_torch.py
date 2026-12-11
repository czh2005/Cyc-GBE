import os

import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
BUNDLE14 = ROOT / "bundle" / "20261114"
FOLDS = ("fold0", "fold1", "fold2")
SEEDS = (42, 2024, 2026)
DEVICE = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

v_df = pd.read_csv(ROOT / "v_labels_4906.csv")
V_LABELS = dict(zip(v_df["entity_id"], v_df["experimental_logPapp"]))
fps_npz = np.load(ROOT / "sota_fps.npz")
FP_IDX = {e: i for i, e in enumerate(list(fps_npz["entity_ids"]))}
FP_R2 = fps_npz["fp_r2"].astype(np.float32)
tab_df = pd.read_csv(ROOT / "sota_tabular_26.csv").set_index("entity_id")
BASE8 = ["MolWt", "ExactMolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "Charge"]

class DualExpertMLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.1), nn.LayerNorm(128),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1), nn.LayerNorm(64)
        )
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)

def train_branch(X_tr, y_tr, X_val, y_val, X_eval_list, seed, epochs=100, patience=15):
    torch.manual_seed(seed); np.random.seed(seed)
    ym, ys = y_tr.mean(), y_tr.std() + 1e-8
    y_tr_s = (y_tr - ym) / ys
    mdl = DualExpertMLP(X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y_tr_s, dtype=torch.float32, device=DEVICE)
    Xv = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
    best_mae, best_state, bad = 1e9, None, 0
    n = len(X_tr)
    for ep in range(epochs):
        mdl.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, 64):
            idx = perm[i:i+64]
            opt.zero_grad()
            loss = ((mdl(Xt[idx]) - yt[idx]) ** 2).mean()
            loss.backward(); opt.step()
        mdl.eval()
        with torch.no_grad():
            pv = mdl(Xv).cpu().numpy() * ys + ym
            mae = float(np.abs(pv - y_val).mean())
        if mae < best_mae - 1e-5:
            best_mae = mae
            best_state = {k: v.cpu().clone() for k, v in mdl.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience: break
    mdl.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    mdl.eval()
    with torch.no_grad():
        return [mdl(torch.tensor(Xe, dtype=torch.float32, device=DEVICE)).cpu().numpy() * ys + ym for Xe in X_eval_list]

t0 = time.time()
s_rows, v_rows = [], []
for fold in FOLDS:
    fdir = BUNDLE14 / fold
    roles = pd.read_csv(fdir / "roles.csv")
    dev = pd.read_csv(fdir / "development.csv")
    dev_y = dict(zip(dev["entity_id"], dev["target_value"]))
    groups = dict(zip(roles["entity_id"], roles["group_id"]))
    T_ids = roles[roles["category"].isin(["T0", "T1", "T2"])]["entity_id"].tolist()
    S_ids = roles[roles["category"] == "S"]["entity_id"].tolist()
    V_ids = roles[roles["category"] == "V"]["entity_id"].tolist()
    y_T = np.array([dev_y[e] for e in T_ids], dtype=np.float32)
    y_S = np.array([dev_y[e] for e in S_ids], dtype=np.float32)
    y_V = np.array([V_LABELS[e] for e in V_ids], dtype=np.float32)

    fp_T, fp_S, fp_V = FP_R2[[FP_IDX[e] for e in T_ids]], FP_R2[[FP_IDX[e] for e in S_ids]], FP_R2[[FP_IDX[e] for e in V_ids]]
    p_T0 = tab_df.loc[T_ids, BASE8].to_numpy(dtype=np.float32)
    p_S0 = tab_df.loc[S_ids, BASE8].to_numpy(dtype=np.float32)
    p_V0 = tab_df.loc[V_ids, BASE8].to_numpy(dtype=np.float32)
    pm, ps = p_T0.mean(0), p_T0.std(0) + 1e-8
    p_T, p_S, p_V = (p_T0-pm)/ps, (p_S0-pm)/ps, (p_V0-pm)/ps

    pS_ft, pV_ft = [], []
    for seed in SEEDS:
        fS, fV = train_branch(fp_T, y_T, fp_S, y_S, [fp_S, fp_V], seed)
        dS, dV = train_branch(p_T, y_T, p_S, y_S, [p_S, p_V], seed + 100)
        pS_ft.append(0.5 * fS + 0.5 * dS)
        pV_ft.append(0.5 * fV + 0.5 * dV)
    for e, yt, yp in zip(S_ids, y_S, np.mean(pS_ft, axis=0)):
        s_rows.append((fold, e, groups[e], float(yt), float(yp)))
    for e, yt, yp in zip(V_ids, y_V, np.mean(pV_ft, axis=0)):
        v_rows.append((fold, e, groups[e], float(yt), float(yp)))

pd.DataFrame(s_rows, columns=["fold", "entity_id", "group_id", "y_true", "FullFT"]).to_csv(ROOT / "results" / "fullft_S.csv", index=False)
pd.DataFrame(v_rows, columns=["fold", "entity_id", "group_id", "y_true", "FullFT"]).to_csv(ROOT / "results" / "fullft_V.csv", index=False)

# Cross-source FullFT
ctx = pd.concat([pd.read_csv(BUNDLE14 / f / "evaluation_context.csv") for f in FOLDS], ignore_index=True).drop_duplicates("entity_id")
ctx["y_true"] = ctx["entity_id"].map(V_LABELS)
eids_all = ctx["entity_id"].tolist()
fp_all = FP_R2[[FP_IDX[e] for e in eids_all]]
p_all = tab_df.loc[eids_all, BASE8].to_numpy(dtype=np.float32)
y_all = ctx["y_true"].values.astype(np.float32)
g_all = ctx["group_id"].values

splits = {
    "Train_TownsendKelly_Test_14Minority": (ctx["paper_source"].isin(["2020_Townsend", "2021_Kelly"]).values, (~ctx["paper_source"].isin(["2020_Townsend", "2021_Kelly"])).values),
    "Leave_Townsend_Out": ((ctx["paper_source"] != "2020_Townsend").values, (ctx["paper_source"] == "2020_Townsend").values),
    "Leave_Kelly_Out": ((ctx["paper_source"] != "2021_Kelly").values, (ctx["paper_source"] == "2021_Kelly").values),
}
cs_preds = {}
for sname, (tr_m, te_m) in splits.items():
    g_tr = g_all[tr_m]
    uniq_g = np.unique(g_tr)
    val_g = set(np.random.default_rng(42).choice(uniq_g, size=max(5, int(0.15*len(uniq_g))), replace=False))
    is_val = np.array([g in val_g for g in g_tr])
    fp_tr, p_tr, y_tr = fp_all[tr_m], p_all[tr_m], y_all[tr_m]
    fp_te, p_te = fp_all[te_m], p_all[te_m]
    pm, ps = p_tr[~is_val].mean(0), p_tr[~is_val].std(0) + 1e-8
    p_ft = []
    for seed in SEEDS:
        f_te = train_branch(fp_tr[~is_val], y_tr[~is_val], fp_tr[is_val], y_tr[is_val], [fp_te], seed)[0]
        d_te = train_branch((p_tr[~is_val]-pm)/ps, y_tr[~is_val], (p_tr[is_val]-pm)/ps, y_tr[is_val], [(p_te-pm)/ps], seed+100)[0]
        p_ft.append(0.5 * f_te + 0.5 * d_te)
    cs_preds[sname] = np.mean(p_ft, axis=0)
np.savez(ROOT / "results" / "fullft_cross_source.npz", **cs_preds)
print(f"Torch FullFT part done in {time.time()-t0:.1f}s!", flush=True)
