import os

import json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import minimize

ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
BUNDLE14 = ROOT / "bundle" / "20261114"
BUNDLE13 = ROOT / "bundle" / "20261113"
sys.path.insert(0, str(BUNDLE14))
import models

FOLDS = ("fold0", "fold1", "fold2")
INNER = ("T0", "T1", "T2")
SEEDS = (42, 2024, 2026)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

v_df = pd.read_csv(ROOT / "v_labels_4906.csv")
V_LABELS = dict(zip(v_df["entity_id"], v_df["experimental_logPapp"]))

df208 = pd.read_csv(BUNDLE14 / "rf_assets" / "RF" / "rf_rdkit_208.csv")
desc208_cols = [c for c in df208.columns if c != "entity_id"]
arr208 = np.clip(np.nan_to_num(df208[desc208_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), -1e9, 1e9).astype(np.float32)
DESC208_MAP = {eid: row for eid, row in zip(df208["entity_id"], arr208)}

def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_fold_data(fold):
    fdir = BUNDLE14 / fold
    npz = np.load(fdir / "molecular_inputs.npz")
    eids = list(npz["entity_ids"])
    eid_to_idx = {e: i for i, e in enumerate(eids)}
    fps = npz["fingerprints"].astype(np.float32)
    descs8 = npz["descriptors"].astype(np.float32)

    roles = pd.read_csv(fdir / "roles.csv")
    dev = pd.read_csv(fdir / "development.csv")
    dev_y = dict(zip(dev["entity_id"], dev["target_value"]))

    splits = {k: [] for k in ("T0", "T1", "T2", "S", "V")}
    groups = {}
    for _, r in roles.iterrows():
        eid = r["entity_id"]
        splits[r["category"]].append(eid)
        groups[eid] = r["group_id"]

    y_map = {}
    for k in ("T0", "T1", "T2", "S"):
        for eid in splits[k]:
            y_map[eid] = float(dev_y[eid])
    for eid in splits["V"]:
        y_map[eid] = float(V_LABELS[eid])

    return eid_to_idx, fps, descs8, splits, groups, y_map

def simplex_fit(P, y):
    k = P.shape[1]
    if k == 1:
        return np.array([1.0])
    def obj(w):
        r = P @ w - y
        return float(np.dot(r, r))
    res = minimize(obj, np.full(k, 1.0 / k), bounds=[(0.0, 1.0)] * k,
                   constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    w = np.clip(res.x, 0.0, 1.0)
    w /= w.sum()
    return 0.999 * w + 0.001 / k

class AdaptHead(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.head = head
    def forward(self, x):
        return self.head(x + self.adapter(x)).flatten()

class WiderHead(nn.Module):
    def __init__(self, hidden=315):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x):
        return self.head(x).flatten()

class ThreeLayerHead(nn.Module):
    def __init__(self, h1=154, h2=64):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(64, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))
    def forward(self, x):
        return self.head(x).flatten()

def train_regressor(model, X_fit, y_fit_raw, X_stop, y_stop_raw, seed, max_ep=100, patience=15, lr=1e-3, wd=1e-4):
    seed_all(seed)
    mu_y, sd_y = float(y_fit_raw.mean()), max(float(y_fit_raw.std()), 1e-8)
    y_fit = torch.tensor((y_fit_raw - mu_y) / sd_y, dtype=torch.float32, device=DEVICE)
    y_stop = torch.tensor(y_stop_raw, dtype=torch.float32, device=DEVICE)
    Xf = torch.tensor(X_fit, dtype=torch.float32, device=DEVICE)
    Xs = torch.tensor(X_stop, dtype=torch.float32, device=DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(seed)
    best_mae, best_ep, best_state = float("inf"), 0, None
    for ep in range(1, max_ep + 1):
        model.train()
        order = rng.permutation(len(Xf))
        for i in range(0, len(order), 64):
            ix = order[i:i+64]
            opt.zero_grad(set_to_none=True)
            pred = model(Xf[ix])
            loss = ((pred - y_fit[ix]) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            sp = model(Xs) * sd_y + mu_y
            mae = float((sp - y_stop).abs().mean())
        if mae < best_mae:
            best_mae, best_ep = mae, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep - best_ep >= patience:
            break
    model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, mu_y, sd_y

def predict_regressor(model, X, mu_y, sd_y):
    with torch.no_grad():
        Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        out = []
        for i in range(0, len(Xt), 256):
            out.append((model(Xt[i:i+256]) * sd_y + mu_y).cpu().numpy())
    return np.concatenate(out)

def load_pretrained_m1_m2(fold, seed, tm, method):
    ckpt = BUNDLE13 / fold / "reused" / f"seed{seed}" / tm / "experts" / method / "checkpoint.pt"
    return torch.load(ckpt, map_location="cpu", weights_only=True)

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

def main():
    t0 = time.time()
    dims = {"fingerprints": 2048, "descriptors": 8, "node_features": 156, "edge_features": 14}
    all_preds = {m: [] for m in ["A1_verify", "HeadOnly_Wider315", "HeadOnly_3Layer154", "FullFT", "CycDERA_F_only", "CycDERA_P_only", "CycDERA_F_P208"]}

    for fold in FOLDS:
        eid_to_idx, fps, descs8, splits, groups, y_map = load_fold_data(fold)
        T_all = splits["T0"] + splits["T1"] + splits["T2"]
        S_ids = splits["S"]
        V_ids = splits["V"]
        X208_all = {eid: DESC208_MAP[eid] for eid in (T_all + S_ids + V_ids)}
        y_T_raw = np.array([y_map[e] for e in T_all], dtype=np.float32)
        y_S_raw = np.array([y_map[e] for e in S_ids], dtype=np.float32)

        for seed in SEEDS:
            print(f"[{fold} seed={seed}] running...", flush=True)

            # Per-inner-path feature extraction & training
            def run_tm_branch(method, build_mode):
                oof_p = {}
                v_preds = []
                for tm in INNER:
                    fit_k = [k for k in INNER if k != tm]
                    fit_ids = [e for k in fit_k for e in splits[k]]
                    y_fit = np.array([y_map[e] for e in fit_ids], dtype=np.float32)

                    st = load_pretrained_m1_m2(fold, seed, tm, method)
                    base_m = models.Model(method, dims).to(DEVICE).eval()
                    base_m.load_state_dict(st["state"], strict=True)
                    key = "fp" if method == "M1" else "desc"

                    if method == "M1":
                        def get_raw(ids): return fps[[eid_to_idx[e] for e in ids]]
                    else:
                        sc_P = st["metadata"]["descriptor_scaler"]
                        mu_P = np.asarray(sc_P["mean"], dtype=np.float32)
                        sd_P = np.asarray(sc_P["std"], dtype=np.float32)
                        def get_raw(ids): return (descs8[[eid_to_idx[e] for e in ids]] - mu_P) / sd_P

                    if build_mode == "FullFT":
                        class FullM(nn.Module):
                            def __init__(self, m, k):
                                super().__init__()
                                self.enc = m.encoders[k]
                                self.head = m.head
                            def forward(self, x): return self.head(self.enc(x)).flatten()
                        mdl = FullM(base_m, key).to(DEVICE)
                        X_fit, X_stop, X_tm, X_V = get_raw(fit_ids), get_raw(S_ids), get_raw(splits[tm]), get_raw(V_ids)
                    else:
                        def get_emb(ids):
                            with torch.no_grad():
                                Xt = torch.tensor(get_raw(ids), dtype=torch.float32, device=DEVICE)
                                out = []
                                for i in range(0, len(Xt), 256):
                                    out.append(base_m.encoders[key](Xt[i:i+256]).cpu().numpy())
                            return np.concatenate(out)
                        X_fit, X_stop, X_tm, X_V = get_emb(fit_ids), get_emb(S_ids), get_emb(splits[tm]), get_emb(V_ids)
                        if build_mode == "Adapt":
                            h = models.scalar_head(64, 64)
                            h.load_state_dict({k.removeprefix("head."): v for k, v in st["state"].items() if k.startswith("head.")})
                            mdl = AdaptHead(h).to(DEVICE)
                        elif build_mode == "Wider315":
                            mdl = WiderHead(315).to(DEVICE)
                        elif build_mode == "ThreeLayer154":
                            mdl = ThreeLayerHead(154, 64).to(DEVICE)
                        else:
                            raise ValueError(build_mode)

                    mdl, mu_y, sd_y = train_regressor(mdl, X_fit, y_fit, X_stop, y_S_raw, seed)
                    oof_p[tm] = predict_regressor(mdl, X_tm, mu_y, sd_y)
                    v_preds.append(predict_regressor(mdl, X_V, mu_y, sd_y))
                return np.concatenate([oof_p[k] for k in INNER]), np.mean(v_preds, axis=0)

            # 1. A1_verify + F_only + P_only
            oof_F, v_F = run_tm_branch("M1", "Adapt")
            oof_P, v_P = run_tm_branch("M2", "Adapt")
            w_A1 = simplex_fit(np.column_stack([oof_F, oof_P]), y_T_raw)
            v_A1 = w_A1[0] * v_F + w_A1[1] * v_P

            # 2. Capacity-matched HeadOnly
            oof_FW, v_FW = run_tm_branch("M1", "Wider315")
            oof_PW, v_PW = run_tm_branch("M2", "Wider315")
            w_W = simplex_fit(np.column_stack([oof_FW, oof_PW]), y_T_raw)
            v_W = w_W[0] * v_FW + w_W[1] * v_PW

            oof_F3, v_F3 = run_tm_branch("M1", "ThreeLayer154")
            oof_P3, v_P3 = run_tm_branch("M2", "ThreeLayer154")
            w_3 = simplex_fit(np.column_stack([oof_F3, oof_P3]), y_T_raw)
            v_3 = w_3[0] * v_F3 + w_3[1] * v_P3

            # 3. FullFT
            oof_FTF, v_FTF = run_tm_branch("M1", "FullFT")
            oof_FTP, v_FTP = run_tm_branch("M2", "FullFT")
            w_FT = simplex_fit(np.column_stack([oof_FTF, oof_FTP]), y_T_raw)
            v_FT = w_FT[0] * v_FTF + w_FT[1] * v_FTP

            # 4. P208 + Adapt (10-epoch base pretrain on T_all, then 3-path Adapt)
            X208_T = np.stack([X208_all[e] for e in T_all])
            X208_S = np.stack([X208_all[e] for e in S_ids])
            mu208 = X208_T.mean(0, keepdims=True)
            sd208 = np.where(X208_T.std(0, keepdims=True) < 1e-8, 1.0, X208_T.std(0, keepdims=True))
            class BaseP208(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.enc = models.DenseEncoder(208, 64)
                    self.head = models.scalar_head(64, 64)
                def forward(self, x): return self.head(self.enc(x)).flatten()
            bp208 = BaseP208().to(DEVICE)
            train_regressor(bp208, (X208_T - mu208)/sd208, y_T_raw, (X208_S - mu208)/sd208, y_S_raw, seed, max_ep=10, patience=10)
            Z_P208 = {}
            for k in ("T0", "T1", "T2", "S", "V"):
                Xk = (np.stack([X208_all[e] for e in splits[k]]) - mu208) / sd208
                with torch.no_grad():
                    Z_P208[k] = bp208.enc(torch.tensor(Xk, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            oof_p208_d, v_p208_l = {}, []
            for tm in INNER:
                fit_k = [k for k in INNER if k != tm]
                X_fit = np.concatenate([Z_P208[k] for k in fit_k])
                y_fit = np.array([y_map[e] for k in fit_k for e in splits[k]], dtype=np.float32)
                h = models.scalar_head(64, 64)
                h.load_state_dict(bp208.head.state_dict())
                mdl, mu_y, sd_y = train_regressor(AdaptHead(h).to(DEVICE), X_fit, y_fit, Z_P208["S"], y_S_raw, seed)
                oof_p208_d[tm] = predict_regressor(mdl, Z_P208[tm], mu_y, sd_y)
                v_p208_l.append(predict_regressor(mdl, Z_P208["V"], mu_y, sd_y))
            oof_P208 = np.concatenate([oof_p208_d[k] for k in INNER])
            v_P208 = np.mean(v_p208_l, axis=0)
            w_208 = simplex_fit(np.column_stack([oof_F, oof_P208]), y_T_raw)
            v_208 = w_208[0] * v_F + w_208[1] * v_P208

            for mname, vp in [
                ("A1_verify", v_A1),
                ("HeadOnly_Wider315", v_W),
                ("HeadOnly_3Layer154", v_3),
                ("FullFT", v_FT),
                ("CycDERA_F_only", v_F),
                ("CycDERA_P_only", v_P),
                ("CycDERA_F_P208", v_208),
            ]:
                for eid, yp in zip(V_ids, vp):
                    all_preds[mname].append({
                        "entity_id": eid, "fold": fold, "seed": seed,
                        "group_id": groups[eid], "y_true": y_map[eid], "y_pred": float(yp)
                    })

    summary = {}
    pred_rows = []
    for mname, rows in all_preds.items():
        dfm = pd.DataFrame(rows)
        df_mean = dfm.groupby(["entity_id", "fold", "group_id"], as_index=False)[["y_true", "y_pred"]].mean()
        summary[mname] = metrics_from_preds(df_mean)
        dfm["method"] = mname
        pred_rows.append(dfm)
        print(f"SUMMARY {mname}: {summary[mname]}", flush=True)

    pd.concat(pred_rows, ignore_index=True).to_csv(ROOT / "results" / "ablations_predictions.csv", index=False)
    with open(ROOT / "results" / "ablations_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE ablations in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
