import os

import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
BUNDLE14 = ROOT / "bundle" / "20261114"
BUNDLE13 = ROOT / "bundle" / "20261113"
sys.path.insert(0, str(BUNDLE14))
import models

FOLDS = ("fold0", "fold1", "fold2")
SEEDS = (42, 2024, 2026)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

v_df = pd.read_csv(ROOT / "v_labels_4906.csv")
V_LABELS = dict(zip(v_df["entity_id"], v_df["experimental_logPapp"]))

md_df = pd.read_csv(ROOT / "md_3d_features.csv")
md_cols = [c for c in md_df.columns if c != "entity_id"]
static3d_cols = ["计算_静态3D_PSA_水", "计算_静态3D_PSA_氯仿"]
MD_MAP = md_df.set_index("entity_id")[md_cols].to_dict(orient="index")

def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class AdaptHead(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.head = head
    def forward(self, x):
        return self.head(x + self.adapter(x)).flatten()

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
        splits[r["category"]].append(r["entity_id"])
        groups[r["entity_id"]] = r["group_id"]
    y_map = {e: float(dev_y[e]) for k in ("T0", "T1", "T2", "S") for e in splits[k]}
    for e in splits["V"]:
        y_map[e] = float(V_LABELS[e])
    return eid_to_idx, fps, descs8, splits, groups, y_map

def main():
    t0 = time.time()
    dims = {"fingerprints": 2048, "descriptors": 8, "node_features": 156, "edge_features": 14}

    # --- PART A: 3D Conformation Controls (2D vs +Static3D vs +MD) with RF & MLP ---
    rows_3d = {m: [] for m in ["RF_2D", "RF_2D_Static3D", "RF_2D_MD50", "MLP_2D", "MLP_2D_Static3D", "MLP_2D_MD50"]}
    for fold in FOLDS:
        eid_to_idx, fps, descs8, splits, groups, y_map = load_fold_data(fold)
        T_ids = splits["T0"] + splits["T1"] + splits["T2"]
        S_ids = splits["S"]
        V_ids = splits["V"]

        def get_extra(ids, cols):
            mat = np.zeros((len(ids), len(cols)), dtype=np.float32)
            for i, e in enumerate(ids):
                row = MD_MAP.get(e, {})
                for j, c in enumerate(cols):
                    v = row.get(c, np.nan)
                    mat[i, j] = np.nan if pd.isna(v) else float(v)
            return mat

        # Impute with T median + z-score
        def prep_extra(cols):
            XT_e = get_extra(T_ids, cols)
            med = np.nanmedian(XT_e, axis=0)
            med = np.where(np.isnan(med), 0.0, med)
            def fill_z(ids, fit_mu=None, fit_sd=None):
                m = get_extra(ids, cols)
                inds = np.isnan(m)
                m[inds] = np.take(med, np.where(inds)[1])
                if fit_mu is None:
                    fit_mu = m.mean(0, keepdims=True)
                    fit_sd = np.where(m.std(0, keepdims=True) < 1e-8, 1.0, m.std(0, keepdims=True))
                return (m - fit_mu) / fit_sd, fit_mu, fit_sd
            XT_z, mu_e, sd_e = fill_z(T_ids)
            XS_z, _, _ = fill_z(S_ids, mu_e, sd_e)
            XV_z, _, _ = fill_z(V_ids, mu_e, sd_e)
            return XT_z, XS_z, XV_z

        XT_2d = np.hstack([fps[[eid_to_idx[e] for e in T_ids]], descs8[[eid_to_idx[e] for e in T_ids]]])
        XS_2d = np.hstack([fps[[eid_to_idx[e] for e in S_ids]], descs8[[eid_to_idx[e] for e in S_ids]]])
        XV_2d = np.hstack([fps[[eid_to_idx[e] for e in V_ids]], descs8[[eid_to_idx[e] for e in V_ids]]])
        mu2d, sd2d = XT_2d.mean(0, keepdims=True), np.where(XT_2d.std(0, keepdims=True) < 1e-8, 1.0, XT_2d.std(0, keepdims=True))

        XT_s3, XS_s3, XV_s3 = prep_extra(static3d_cols)
        XT_md, XS_md, XV_md = prep_extra(md_cols)

        yT = np.array([y_map[e] for e in T_ids], dtype=np.float32)
        yS = np.array([y_map[e] for e in S_ids], dtype=np.float32)
        yV = np.array([y_map[e] for e in V_ids], dtype=np.float32)

        feat_sets = [
            ("2D", XT_2d, XS_2d, XV_2d, (XT_2d-mu2d)/sd2d, (XS_2d-mu2d)/sd2d, (XV_2d-mu2d)/sd2d),
            ("2D_Static3D", np.hstack([XT_2d, XT_s3]), np.hstack([XS_2d, XS_s3]), np.hstack([XV_2d, XV_s3]),
             np.hstack([(XT_2d-mu2d)/sd2d, XT_s3]), np.hstack([(XS_2d-mu2d)/sd2d, XS_s3]), np.hstack([(XV_2d-mu2d)/sd2d, XV_s3])),
            ("2D_MD50", np.hstack([XT_2d, XT_md]), np.hstack([XS_2d, XS_md]), np.hstack([XV_2d, XV_md]),
             np.hstack([(XT_2d-mu2d)/sd2d, XT_md]), np.hstack([(XS_2d-mu2d)/sd2d, XS_md]), np.hstack([(XV_2d-mu2d)/sd2d, XV_md])),
        ]

        for seed in SEEDS:
            for tag, XTr, XSr, XVr, XTm, XSm, XVm in feat_sets:
                rf = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=8)
                rf.fit(XTr, yT)
                p_rf = rf.predict(XVr)
                for eid, yt, yp in zip(V_ids, yV, p_rf):
                    rows_3d[f"RF_{tag}"].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})

                seed_all(seed)
                mlp = nn.Sequential(nn.Linear(XTm.shape[1], 128), nn.ReLU(), nn.Dropout(0.1),
                                    nn.Linear(128, 64), nn.ReLU(), nn.LayerNorm(64),
                                    nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)).to(DEVICE)
                opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
                mu_y, sd_y = float(yT.mean()), float(yT.std())
                yTn = torch.tensor((yT - mu_y) / sd_y, dtype=torch.float32, device=DEVICE)
                XTt = torch.tensor(XTm, dtype=torch.float32, device=DEVICE)
                XSt = torch.tensor(XSm, dtype=torch.float32, device=DEVICE)
                XVt = torch.tensor(XVm, dtype=torch.float32, device=DEVICE)
                rng = np.random.default_rng(seed)
                best_mae, best_ep, best_st = float("inf"), 0, None
                for ep in range(1, 101):
                    mlp.train()
                    order = rng.permutation(len(XTt))
                    for i in range(0, len(order), 64):
                        ix = order[i:i+64]
                        opt.zero_grad(set_to_none=True)
                        loss = ((mlp(XTt[ix]).flatten() - yTn[ix]) ** 2).mean()
                        loss.backward()
                        opt.step()
                    mlp.eval()
                    with torch.no_grad():
                        mae = float(np.abs((mlp(XSt).flatten().cpu().numpy() * sd_y + mu_y) - yS).mean())
                    if mae < best_mae:
                        best_mae, best_ep = mae, ep
                        best_st = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
                    if ep - best_ep >= 15:
                        break
                mlp.load_state_dict(best_st, strict=True)
                mlp.eval()
                with torch.no_grad():
                    p_mlp = mlp(XVt).flatten().cpu().numpy() * sd_y + mu_y
                for eid, yt, yp in zip(V_ids, yV, p_mlp):
                    rows_3d[f"MLP_{tag}"].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})

    summary_3d = {}
    for m, rows in rows_3d.items():
        dfm = pd.DataFrame(rows).groupby(["entity_id", "fold", "group_id"], as_index=False)[["y_true", "y_pred"]].mean()
        ae = np.abs(dfm["y_pred"] - dfm["y_true"])
        g = dfm.assign(ae=ae).groupby("group_id")["ae"]
        summary_3d[m] = {"mol_MAE": round(float(ae.mean()), 5), "group_MAE": round(float(g.mean().mean()), 5)}
        print("3D SUMMARY", m, summary_3d[m], flush=True)

    # --- PART B: Few-shot Scaffold Adaptation (k = 5, 10, 20 on unseen V scaffolds with n >= 25) ---
    fs_records = []
    for fold in FOLDS:
        eid_to_idx, fps, descs8, splits, groups, y_map = load_fold_data(fold)
        T_ids = splits["T0"] + splits["T1"] + splits["T2"]
        V_ids = splits["V"]
        by_grp = {}
        for e in V_ids:
            by_grp.setdefault(groups[e], []).append(e)
        large_v_grps = {g: es for g, es in by_grp.items() if len(es) >= 25}
        print(f"[{fold}] Few-shot target scaffolds (n>=25): {len(large_v_grps)}", flush=True)

        for seed in SEEDS:
            st_F = torch.load(BUNDLE13 / fold / "reused" / f"seed{seed}" / "T0" / "experts" / "M1" / "checkpoint.pt", map_location="cpu", weights_only=True)
            st_P = torch.load(BUNDLE13 / fold / "reused" / f"seed{seed}" / "T0" / "experts" / "M2" / "checkpoint.pt", map_location="cpu", weights_only=True)
            m1 = models.Model("M1", dims).to(DEVICE).eval(); m1.load_state_dict(st_F["state"], strict=True)
            m2 = models.Model("M2", dims).to(DEVICE).eval(); m2.load_state_dict(st_P["state"], strict=True)
            sc_P = st_P["metadata"]["descriptor_scaler"]
            mu_P, sd_P = np.asarray(sc_P["mean"], dtype=np.float32), np.asarray(sc_P["std"], dtype=np.float32)

            def get_z(ids):
                ix = [eid_to_idx[e] for e in ids]
                with torch.no_grad():
                    zf = m1.encoders["fp"](torch.tensor(fps[ix], dtype=torch.float32, device=DEVICE)).cpu().numpy()
                    zp = m2.encoders["desc"](torch.tensor((descs8[ix]-mu_P)/sd_P, dtype=torch.float32, device=DEVICE)).cpu().numpy()
                return zf, zp

            XT_rf = np.hstack([fps[[eid_to_idx[e] for e in T_ids]], descs8[[eid_to_idx[e] for e in T_ids]]])
            yT_rf = np.array([y_map[e] for e in T_ids], dtype=np.float32)
            mu_y, sd_y = float(yT_rf.mean()), float(yT_rf.std())

            rng = np.random.default_rng(seed)
            for grp, es in large_v_grps.items():
                perm = rng.permutation(len(es))
                es_shuf = [es[i] for i in perm]
                # Fixed query set = last (len - 20) molecules so k=0,5,10,20 compare on identical query molecules
                q_ids = es_shuf[20:]
                yq = np.array([y_map[e] for e in q_ids], dtype=np.float32)
                zq_f, zq_p = get_z(q_ids)
                Xq_rf = np.hstack([fps[[eid_to_idx[e] for e in q_ids]], descs8[[eid_to_idx[e] for e in q_ids]]])

                # k=0 zero-shot M1+M2 average
                with torch.no_grad():
                    p0_f = m1.head(torch.tensor(zq_f, dtype=torch.float32, device=DEVICE)).flatten().cpu().numpy() * sd_y + mu_y
                    p0_p = m2.head(torch.tensor(zq_p, dtype=torch.float32, device=DEVICE)).flatten().cpu().numpy() * sd_y + mu_y
                p0 = 0.5 * p0_f + 0.5 * p0_p
                rf0 = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=8).fit(XT_rf, yT_rf)
                fs_records.append({"fold": fold, "seed": seed, "group_id": grp, "k": 0, "method": "ZeroShot_Base", "MAE": float(np.abs(p0 - yq).mean())})
                fs_records.append({"fold": fold, "seed": seed, "group_id": grp, "k": 0, "method": "RF_2D", "MAE": float(np.abs(rf0.predict(Xq_rf) - yq).mean())})

                for k in (5, 10, 20):
                    sup_ids = es_shuf[:k]
                    ys = np.array([y_map[e] for e in sup_ids], dtype=np.float32)
                    zs_f, zs_p = get_z(sup_ids)
                    Xs_rf = np.hstack([fps[[eid_to_idx[e] for e in sup_ids]], descs8[[eid_to_idx[e] for e in sup_ids]]])

                    # RF retrained with 10x weight on k support samples
                    X_comb = np.vstack([XT_rf, Xs_rf])
                    y_comb = np.concatenate([yT_rf, ys])
                    sw = np.concatenate([np.ones(len(XT_rf)), np.full(k, 10.0)])
                    rf_k = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=8).fit(X_comb, y_comb, sample_weight=sw)
                    fs_records.append({"fold": fold, "seed": seed, "group_id": grp, "k": k, "method": "RF_2D", "MAE": float(np.abs(rf_k.predict(Xq_rf) - yq).mean())})

                    # HeadOnly vs Adapter+Head on k support samples (30 steps AdamW)
                    for mode in ("HeadOnly_FS", "CycDERA_Adapter_FS"):
                        preds_branch = []
                        for z_sup, z_qry, st in [(zs_f, zq_f, st_F), (zs_p, zq_p, st_P)]:
                            h = models.scalar_head(64, 64)
                            h.load_state_dict({kk.removeprefix("head."): vv for kk, vv in st["state"].items() if kk.startswith("head.")})
                            mdl = (h if mode == "HeadOnly_FS" else AdaptHead(h)).to(DEVICE)
                            opt = torch.optim.AdamW(mdl.parameters(), lr=2e-3, weight_decay=1e-4)
                            zst = torch.tensor(z_sup, dtype=torch.float32, device=DEVICE)
                            yst = torch.tensor((ys - mu_y) / sd_y, dtype=torch.float32, device=DEVICE)
                            mdl.train()
                            for _ in range(30):
                                opt.zero_grad(set_to_none=True)
                                loss = ((mdl(zst).flatten() - yst) ** 2).mean()
                                loss.backward()
                                opt.step()
                            mdl.eval()
                            with torch.no_grad():
                                preds_branch.append(mdl(torch.tensor(z_qry, dtype=torch.float32, device=DEVICE)).flatten().cpu().numpy() * sd_y + mu_y)
                        pk = 0.5 * preds_branch[0] + 0.5 * preds_branch[1]
                        fs_records.append({"fold": fold, "seed": seed, "group_id": grp, "k": k, "method": mode, "MAE": float(np.abs(pk - yq).mean())})

    df_fs = pd.DataFrame(fs_records)
    fs_summary = df_fs.groupby(["k", "method"])["MAE"].mean().round(5).unstack().to_dict(orient="index")
    print("FEW-SHOT SUMMARY:", json.dumps(fs_summary, indent=2), flush=True)
    with open(ROOT / "results" / "fewshot_3d_summary.json", "w") as f:
        json.dump({"3d_controls": summary_3d, "fewshot": fs_summary}, f, indent=2)
    print(f"DONE fewshot+3D in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
