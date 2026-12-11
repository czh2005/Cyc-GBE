import os

import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
BUNDLE14 = ROOT / "bundle" / "20261114"
FOLDS = ("fold0", "fold1", "fold2")
SEEDS = (42, 2024, 2026)

v_df = pd.read_csv(ROOT / "v_labels_4906.csv")
V_LABELS = dict(zip(v_df["entity_id"], v_df["experimental_logPapp"]))

df208 = pd.read_csv(BUNDLE14 / "rf_assets" / "RF" / "rf_rdkit_208.csv")
desc208_cols = [c for c in df208.columns if c != "entity_id"]
arr208 = np.clip(np.nan_to_num(df208[desc208_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), -1e9, 1e9).astype(np.float32)
DESC208_MAP = {eid: row for eid, row in zip(df208["entity_id"], arr208)}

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
    all_preds = {}
    for feat_set in ("FP_Desc8", "FP_Desc208"):
        for algo in ("XGBoost", "LightGBM", "CatBoost"):
            all_preds[f"{algo}_{feat_set}"] = []

    for fold in FOLDS:
        fdir = BUNDLE14 / fold
        npz = np.load(fdir / "molecular_inputs.npz")
        eids = list(npz["entity_ids"])
        eid_to_idx = {e: i for i, e in enumerate(eids)}
        fps = npz["fingerprints"].astype(np.float32)
        descs8 = npz["descriptors"].astype(np.float32)
        roles = pd.read_csv(fdir / "roles.csv")
        dev = pd.read_csv(fdir / "development.csv")
        dev_y = dict(zip(dev["entity_id"], dev["target_value"]))

        T_ids = roles[roles["category"].isin(["T0", "T1", "T2"])]["entity_id"].tolist()
        S_ids = roles[roles["category"] == "S"]["entity_id"].tolist()
        V_ids = roles[roles["category"] == "V"]["entity_id"].tolist()
        groups = dict(zip(roles["entity_id"], roles["group_id"]))

        y_T = np.array([dev_y[e] for e in T_ids], dtype=np.float32)
        y_S = np.array([dev_y[e] for e in S_ids], dtype=np.float32)
        y_V = np.array([V_LABELS[e] for e in V_ids], dtype=np.float32)

        def build_X(ids, feat_set):
            ix = [eid_to_idx[e] for e in ids]
            if feat_set == "FP_Desc8":
                return np.hstack([fps[ix], descs8[ix]])
            return np.hstack([fps[ix], np.stack([DESC208_MAP[e] for e in ids])])

        for feat_set in ("FP_Desc8", "FP_Desc208"):
            XT, XS, XV = build_X(T_ids, feat_set), build_X(S_ids, feat_set), build_X(V_ids, feat_set)
            for seed in SEEDS:
                print(f"[{fold} {feat_set} seed={seed}] fitting GBDTs...")
                # XGBoost
                mx = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8,
                                      colsample_bytree=0.5, random_state=seed, n_jobs=8, early_stopping_rounds=50, eval_metric="mae")
                mx.fit(XT, y_T, eval_set=[(XS, y_S)], verbose=False)
                px = mx.predict(XV)

                # LightGBM
                ml = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8,
                                       colsample_bytree=0.5, random_state=seed, n_jobs=8, verbose=-1)
                ml.fit(XT, y_T, eval_set=[(XS, y_S)], callbacks=[lgb.early_stopping(50, verbose=False)])
                pl = ml.predict(XV)

                # CatBoost
                mc = CatBoostRegressor(iterations=2000, learning_rate=0.04, depth=6, random_seed=seed,
                                       thread_count=8, verbose=False)
                mc.fit(XT, y_T, eval_set=(XS, y_S), early_stopping_rounds=50, verbose=False)
                pc = mc.predict(XV)

                for algo, pv in [("XGBoost", px), ("LightGBM", pl), ("CatBoost", pc)]:
                    key = f"{algo}_{feat_set}"
                    for eid, yt, yp in zip(V_ids, y_V, pv):
                        all_preds[key].append({"entity_id": eid, "fold": fold, "seed": seed,
                                               "group_id": groups[eid], "y_true": float(yt), "y_pred": float(yp)})

    summary = {}
    pred_rows = []
    for k, rows in all_preds.items():
        dfm = pd.DataFrame(rows)
        df_mean = dfm.groupby(["entity_id", "fold", "group_id"], as_index=False)[["y_true", "y_pred"]].mean()
        summary[k] = metrics_from_preds(df_mean)
        dfm["method"] = k
        pred_rows.append(dfm)
        print(f"GBDT SUMMARY {k}: {summary[k]}")

    pd.concat(pred_rows, ignore_index=True).to_csv(ROOT / "results" / "gbdt_predictions.csv", index=False)
    with open(ROOT / "results" / "gbdt_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE GBDT in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
