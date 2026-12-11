import os

import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
BUNDLE14 = ROOT / "bundle" / "20261114"
FOLDS = ("fold0", "fold1", "fold2")
SEEDS = (42, 2024, 2026)

v_df = pd.read_csv(ROOT / "v_labels_4906.csv")
V_LABELS = dict(zip(v_df["entity_id"], v_df["experimental_logPapp"]))

fps_npz = np.load(ROOT / "sota_fps.npz")
FP_IDX = {e: i for i, e in enumerate(list(fps_npz["entity_ids"]))}
FP_R2 = fps_npz["fp_r2"].astype(np.float32)

tab_df = pd.read_csv(ROOT / "sota_tabular_26.csv").set_index("entity_id")
BASE8 = ["MolWt", "ExactMolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "Charge"]
CHAM8 = ["Static3D_PSA_chcl3", "dStatic3D_PSA", "dMD_Rg", "dMD_SASA",
         "dMD_PolarSASA", "dMD_PolarSASA_frac", "dMD_IMHB", "dMD_CisAmide"]
BASE8_CHAM = BASE8 + CHAM8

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
    cfgs = [
        ("CatBoost_R2_Desc8_GW025_RMSE", "cb", BASE8, 0.25),
        ("CatBoost_R2_Desc8_GW050_RMSE", "cb", BASE8, 0.50),
        ("CatBoost_R2_Desc8_Cham8_GW000_RMSE", "cb", BASE8_CHAM, 0.0),
        ("CatBoost_R2_Desc8_Cham8_GW025_RMSE", "cb", BASE8_CHAM, 0.25),
        ("XGBoost_R2_Desc8_GW025_RMSE", "xgb", BASE8, 0.25),
    ]
    preds_V = {c[0]: [] for c in cfgs}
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

        def build_X(ids, cols, med=None):
            fp_mat = FP_R2[[FP_IDX[e] for e in ids]]
            t_mat = tab_df.loc[ids, cols].to_numpy(dtype=np.float32)
            if med is None:
                med = np.nanmedian(t_mat, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
            inds = np.isnan(t_mat)
            if inds.any():
                t_mat[inds] = np.take(med, np.where(inds)[1])
            return np.hstack([fp_mat, t_mat]), med

        for mname, algo, cols, alpha in cfgs:
            XT, med = build_X(T_ids, cols)
            XS, _ = build_X(S_ids, cols, med)
            XV, _ = build_X(V_ids, cols, med)
            sw = np.ones(len(T_ids), dtype=np.float32) if alpha == 0.0 else np.array([1.0 / (grp_counts[groups[e]] ** alpha) for e in T_ids], dtype=np.float32)
            sw /= sw.mean()
            for seed in SEEDS:
                if algo == "cb":
                    mdl = CatBoostRegressor(iterations=2500, learning_rate=0.04, depth=6, random_seed=seed, thread_count=8, verbose=False)
                    mdl.fit(XT, y_T, sample_weight=sw, eval_set=(XS, y_S), early_stopping_rounds=60, verbose=False)
                else:
                    mdl = xgb.XGBRegressor(n_estimators=2500, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.5, random_state=seed, n_jobs=8, early_stopping_rounds=60, eval_metric="rmse")
                    mdl.fit(XT, y_T, sample_weight=sw, eval_set=[(XS, y_S)], verbose=False)
                pV = mdl.predict(XV)
                for eid, yt, yp in zip(V_ids, y_V, pV):
                    preds_V[mname].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})

    summary = {}
    all_v = []
    for mname, rows in preds_V.items():
        dfm = pd.DataFrame(rows)
        df_mean = dfm.groupby(["entity_id", "fold", "group_id"], as_index=False)[["y_true", "y_pred"]].mean()
        summary[mname] = metrics_from_preds(df_mean)
        dfm["method"] = mname
        all_v.append(dfm)
        print(f"RMSE+CHAM {mname}: {summary[mname]}", flush=True)
    pd.concat(all_v, ignore_index=True).to_csv(ROOT / "results" / "sota_rmse_cham_V.csv", index=False)
    with open(ROOT / "results" / "sota_rmse_cham_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
