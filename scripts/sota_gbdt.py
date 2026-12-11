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
fp_eids = list(fps_npz["entity_ids"])
FP_IDX = {e: i for i, e in enumerate(fp_eids)}
FP_R2 = fps_npz["fp_r2"].astype(np.float32)
FP_MULTI = np.hstack([
    fps_npz["fp_r1"], fps_npz["fp_r2"], fps_npz["fp_r3"],
    fps_npz["fp_maccs"], fps_npz["fp_ap"]
]).astype(np.float32)

tab_df = pd.read_csv(ROOT / "sota_tabular_26.csv").set_index("entity_id")
BASE8_COLS = ["MolWt", "ExactMolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "Charge"]
MACRO18_COLS = BASE8_COLS + ["RingCount", "MaxRingSize", "AromaticRings", "AliphaticRings",
                              "FractionCSP3", "NumAmides", "NumNMeAmides", "NMeFrac", "HBD_per_TPSA", "HeavyAtoms"]
CHAM26_COLS = MACRO18_COLS + ["Static3D_PSA_chcl3", "dStatic3D_PSA", "dMD_Rg", "dMD_SASA",
                              "dMD_PolarSASA", "dMD_PolarSASA_frac", "dMD_IMHB", "dMD_CisAmide"]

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
    models_cfg = [
        ("CatBoost_Base8_GW05_MAE", "cb", "r2", BASE8_COLS, 0.5),
        ("CatBoost_Base8_GW10_MAE", "cb", "r2", BASE8_COLS, 1.0),
        ("CatBoost_MultiFP_Macro18_GW05_MAE", "cb", "multi", MACRO18_COLS, 0.5),
        ("CatBoost_MultiFP_Cham26_GW05_MAE", "cb", "multi", CHAM26_COLS, 0.5),
        ("CatBoost_MultiFP_Cham26_GW00_MAE", "cb", "multi", CHAM26_COLS, 0.0),
        ("XGBoost_MultiFP_Cham26_GW05_L1", "xgb", "multi", CHAM26_COLS, 0.5),
    ]
    preds_V = {m[0]: [] for m in models_cfg}
    preds_S = {m[0]: [] for m in models_cfg}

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

        # Group counts in T
        grp_counts = pd.Series([groups[e] for e in T_ids]).value_counts().to_dict()

        def build_X(ids, fp_kind, cols, med=None):
            ix = [FP_IDX[e] for e in ids]
            fp_mat = FP_R2[ix] if fp_kind == "r2" else FP_MULTI[ix]
            t_mat = tab_df.loc[ids, cols].to_numpy(dtype=np.float32)
            if med is None:
                med = np.nanmedian(t_mat, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
            inds = np.isnan(t_mat)
            if inds.any():
                t_mat[inds] = np.take(med, np.where(inds)[1])
            return np.hstack([fp_mat, t_mat]), med

        for mname, algo, fp_kind, cols, alpha in models_cfg:
            XT, med = build_X(T_ids, fp_kind, cols)
            XS, _ = build_X(S_ids, fp_kind, cols, med)
            XV, _ = build_X(V_ids, fp_kind, cols, med)

            if alpha == 0.0:
                sw = np.ones(len(T_ids), dtype=np.float32)
            else:
                sw = np.array([1.0 / (grp_counts[groups[e]] ** alpha) for e in T_ids], dtype=np.float32)
                sw /= sw.mean()

            for seed in SEEDS:
                print(f"[{fold} {mname} seed={seed}] fitting...", flush=True)
                if algo == "cb":
                    mdl = CatBoostRegressor(
                        iterations=3000, learning_rate=0.03, depth=6, l2_leaf_reg=5.0,
                        loss_function="MAE", eval_metric="MAE", random_seed=seed,
                        thread_count=8, verbose=False
                    )
                    mdl.fit(XT, y_T, sample_weight=sw, eval_set=(XS, y_S), early_stopping_rounds=80, verbose=False)
                else:
                    mdl = xgb.XGBRegressor(
                        n_estimators=3000, learning_rate=0.03, max_depth=6, subsample=0.8,
                        colsample_bytree=0.4, reg_lambda=5.0, objective="reg:absoluteerror",
                        eval_metric="mae", random_state=seed, n_jobs=8, early_stopping_rounds=80
                    )
                    mdl.fit(XT, y_T, sample_weight=sw, eval_set=[(XS, y_S)], verbose=False)

                pS = mdl.predict(XS)
                pV = mdl.predict(XV)
                for eid, yt, yp in zip(S_ids, y_S, pS):
                    preds_S[mname].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})
                for eid, yt, yp in zip(V_ids, y_V, pV):
                    preds_V[mname].append({"entity_id": eid, "fold": fold, "seed": seed, "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})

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
        print(f"SOTA GBDT {mname}: {summary[mname]}", flush=True)

    pd.concat(all_v, ignore_index=True).to_csv(ROOT / "results" / "sota_gbdt_V.csv", index=False)
    pd.concat(all_s, ignore_index=True).to_csv(ROOT / "results" / "sota_gbdt_S.csv", index=False)
    with open(ROOT / "results" / "sota_gbdt_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE sota_gbdt in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
