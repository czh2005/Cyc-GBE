import os
import shutil

import json, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
BUNDLE14 = ROOT / "bundle" / "20261114"
FOLDS = ("fold0", "fold1", "fold2")
SEEDS = (42, 2024, 2026)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

v_df = pd.read_csv(ROOT / "v_labels_4906.csv")
V_LABELS = dict(zip(v_df["entity_id"], v_df["experimental_logPapp"]))

df_smi = pd.read_csv(BUNDLE14 / "cpmp_assets/shared/structures.csv")
SMI_MAP = dict(zip(df_smi["entity_id"], df_smi["canonical_isomeric_smiles"]))

fps_npz = np.load(ROOT / "sota_fps.npz")
fp_eids = list(fps_npz["entity_ids"])
FP_IDX = {e: i for i, e in enumerate(fp_eids)}
FP_MULTI = np.hstack([
    fps_npz["fp_r1"], fps_npz["fp_r2"], fps_npz["fp_r3"],
    fps_npz["fp_maccs"], fps_npz["fp_ap"]
]).astype(np.float32)

tab_df = pd.read_csv(ROOT / "sota_tabular_26.csv").set_index("entity_id")
CHAM26_COLS = [c for c in tab_df.columns]

def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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

class ResBlock(nn.Module):
    def __init__(self, d, drop=0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d),
            nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d),
        )
    def forward(self, x):
        return x + self.block(x)

class TabularResNet(nn.Module):
    def __init__(self, d_in, d_hid=384, n_blocks=3, drop=0.25):
        super().__init__()
        self.inp = nn.Linear(d_in, d_hid)
        self.blocks = nn.Sequential(*[ResBlock(d_hid, drop) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(d_hid), nn.SiLU(), nn.Linear(d_hid, 1))
    def forward(self, x):
        return self.head(self.blocks(self.inp(x))).flatten()

def run_resnet_gw(XT, yT, sw, XS, yS, XV, seed):
    seed_all(seed)
    mu_y, sd_y = float(yT.mean()), max(float(yT.std()), 1e-8)
    yTn = torch.tensor((yT - mu_y) / sd_y, dtype=torch.float32, device=DEVICE)
    swt = torch.tensor(sw, dtype=torch.float32, device=DEVICE)
    XTt = torch.tensor(XT, dtype=torch.float32, device=DEVICE)
    XSt = torch.tensor(XS, dtype=torch.float32, device=DEVICE)
    XVt = torch.tensor(XV, dtype=torch.float32, device=DEVICE)

    mdl = TabularResNet(XT.shape[1], d_hid=384, n_blocks=3, drop=0.25).to(DEVICE)
    opt = torch.optim.AdamW(mdl.parameters(), lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
    crit = nn.SmoothL1Loss(reduction="none", beta=0.5)
    rng = np.random.default_rng(seed)

    best_mae, best_ep, best_st = float("inf"), 0, None
    for ep in range(1, 81):
        mdl.train()
        order = rng.permutation(len(XTt))
        for i in range(0, len(order), 64):
            ix = order[i:i+64]
            opt.zero_grad(set_to_none=True)
            loss = (crit(mdl(XTt[ix]), yTn[ix]) * swt[ix]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step()
        sched.step()
        mdl.eval()
        with torch.no_grad():
            sp = mdl(XSt).cpu().numpy() * sd_y + mu_y
            mae = float(np.abs(sp - yS).mean())
        if mae < best_mae:
            best_mae, best_ep = mae, ep
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        if ep - best_ep >= 15:
            break
    mdl.load_state_dict(best_st, strict=True)
    mdl.eval()
    with torch.no_grad():
        pS = mdl(XSt).cpu().numpy() * sd_y + mu_y
        pV = mdl(XVt).cpu().numpy() * sd_y + mu_y
    return pS, pV

def main():
    t0 = time.time()
    preds_V = {"TabularResNet_MultiCham_GW05": [], "Chemprop_DMPNN_Cham26": []}
    preds_S = {"TabularResNet_MultiCham_GW05": [], "Chemprop_DMPNN_Cham26": []}

    cp_work = ROOT / "chemprop_runs"
    cp_work.mkdir(exist_ok=True)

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

        grp_counts = pd.Series([groups[e] for e in T_ids]).value_counts().to_dict()
        sw = np.array([1.0 / (grp_counts[groups[e]] ** 0.5) for e in T_ids], dtype=np.float32)
        sw /= sw.mean()

        # Prepare tabular 26 imputed & z-scored
        t_T = tab_df.loc[T_ids, CHAM26_COLS].to_numpy(dtype=np.float32)
        med = np.nanmedian(t_T, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        def get_tab(ids, mu=None, sd=None):
            m = tab_df.loc[ids, CHAM26_COLS].to_numpy(dtype=np.float32)
            inds = np.isnan(m)
            if inds.any():
                m[inds] = np.take(med, np.where(inds)[1])
            if mu is None:
                mu = m.mean(0, keepdims=True)
                sd = np.where(m.std(0, keepdims=True) < 1e-8, 1.0, m.std(0, keepdims=True))
            return (m - mu) / sd, mu, sd

        tTz, mu_t, sd_t = get_tab(T_ids)
        tSz, _, _ = get_tab(S_ids, mu_t, sd_t)
        tVz, _, _ = get_tab(V_ids, mu_t, sd_t)

        XT_res = np.hstack([FP_MULTI[[FP_IDX[e] for e in T_ids]], tTz])
        XS_res = np.hstack([FP_MULTI[[FP_IDX[e] for e in S_ids]], tSz])
        XV_res = np.hstack([FP_MULTI[[FP_IDX[e] for e in V_ids]], tVz])

        # Write Chemprop CSVs + features CSVs for this fold
        f_cp = cp_work / fold
        f_cp.mkdir(exist_ok=True)
        for tag, ids, ys, tmat in [("train", T_ids, y_T, tTz), ("val", S_ids, y_S, tSz), ("test", V_ids, y_V, tVz)]:
            pd.DataFrame({"smiles": [SMI_MAP[e] for e in ids], "logPapp": ys}).to_csv(f_cp / f"{tag}.csv", index=False)
            pd.DataFrame(tmat, columns=CHAM26_COLS).to_csv(f_cp / f"{tag}_feat.csv", index=False)

        for seed in SEEDS:
            print(f"[{fold} seed={seed}] running TabularResNet + Chemprop D-MPNN...", flush=True)
            pS_r, pV_r = run_resnet_gw(XT_res, y_T, sw, XS_res, y_S, XV_res, seed)
            for eid, yt, yp in zip(S_ids, y_S, pS_r):
                preds_S["TabularResNet_MultiCham_GW05"].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})
            for eid, yt, yp in zip(V_ids, y_V, pV_r):
                preds_V["TabularResNet_MultiCham_GW05"].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})

            # Chemprop D-MPNN via chemprop CLI in active Python environment
            sdir = f_cp / f"seed{seed}"
            cmd_tr = [
                shutil.which("chemprop_train") or "chemprop_train",
                "--data_path", str(f_cp / "train.csv"),
                "--separate_val_path", str(f_cp / "val.csv"),
                "--separate_test_path", str(f_cp / "test.csv"),
                "--features_path", str(f_cp / "train_feat.csv"),
                "--separate_val_features_path", str(f_cp / "val_feat.csv"),
                "--separate_test_features_path", str(f_cp / "test_feat.csv"),
                "--no_features_scaling",
                "--dataset_type", "regression",
                "--metric", "mae",
                "--epochs", "45",
                "--hidden_size", "300",
                "--depth", "4",
                "--ffn_num_layers", "2",
                "--batch_size", "64",
                "--seed", str(seed),
                "--save_dir", str(sdir),
                "--save_preds",
                "--quiet",
            ]
            subprocess.run(cmd_tr, check=True)
            # Also predict on val (S) for stacking
            cmd_pv = [
                shutil.which("chemprop_predict") or "chemprop_predict",
                "--test_path", str(f_cp / "val.csv"),
                "--features_path", str(f_cp / "val_feat.csv"),
                "--no_features_scaling",
                "--checkpoint_dir", str(sdir),
                "--preds_path", str(sdir / "val_preds.csv"),
            ]
            subprocess.run(cmd_pv, check=True)

            pS_cp = pd.read_csv(sdir / "val_preds.csv")["logPapp"].to_numpy()
            pV_cp = pd.read_csv(sdir / "test_preds.csv")["logPapp"].to_numpy()
            for eid, yt, yp in zip(S_ids, y_S, pS_cp):
                preds_S["Chemprop_DMPNN_Cham26"].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})
            for eid, yt, yp in zip(V_ids, y_V, pV_cp):
                preds_V["Chemprop_DMPNN_Cham26"].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})

    summary = {}
    all_v, all_s = [], []
    for mname, rows in preds_V.items():
        dfm = pd.DataFrame(rows)
        df_mean = dfm.groupby(["entity_id", "fold", "group_id"], as_index=False)[["y_true", "y_pred"]].mean()
        summary[mname] = metrics_from_preds(df_mean)
        dfm["method"] = mname
        all_v.append(dfm)
        dfs = pd.DataFrame(preds_S[mname])
        dfs["method"] = mname
        all_s.append(dfs)
        print(f"SOTA DEEP {mname}: {summary[mname]}", flush=True)

    pd.concat(all_v, ignore_index=True).to_csv(ROOT / "results" / "sota_deep_V.csv", index=False)
    pd.concat(all_s, ignore_index=True).to_csv(ROOT / "results" / "sota_deep_S.csv", index=False)
    with open(ROOT / "results" / "sota_deep_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE sota_deep in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
