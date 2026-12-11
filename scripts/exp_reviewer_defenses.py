import os

import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
import xgboost as xgb

ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
BUNDLE14 = ROOT / "bundle" / "20261114"
FOLDS = ("fold0", "fold1", "fold2")
SEEDS = (42, 2024, 2026)

v_df = pd.read_csv(ROOT / "v_labels_4906.csv")
V_LABELS = dict(zip(v_df["entity_id"], v_df["experimental_logPapp"]))
V_GROUPS = dict(zip(v_df["entity_id"], v_df["group_id"]))

fps_npz = np.load(ROOT / "sota_fps.npz")
FP_IDX = {e: i for i, e in enumerate(list(fps_npz["entity_ids"]))}
FP_R2 = fps_npz["fp_r2"].astype(np.float32)

tab_df = pd.read_csv(ROOT / "sota_tabular_26.csv").set_index("entity_id")
md_df = pd.read_csv(ROOT / "md_3d_features.csv").set_index("entity_id")

BASE8 = ["MolWt", "ExactMolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "Charge"]
STATIC3D = ["计算_静态3D_PSA_水", "计算_静态3D_PSA_氯仿"]
MD50 = list(md_df.columns)
CHAM26 = [c for c in tab_df.columns if c not in BASE8]

def get_X(eids, mode):
    idx = [FP_IDX[e] for e in eids]
    fp = FP_R2[idx]
    b8 = tab_df.loc[eids, BASE8].to_numpy(dtype=np.float32)
    if mode == "Base8":
        return np.hstack([fp, b8])
    elif mode == "Static3D":
        s3 = md_df.loc[eids, STATIC3D].to_numpy(dtype=np.float32)
        s3 = np.nan_to_num(s3, nan=0.0)
        return np.hstack([fp, b8, s3])
    elif mode == "MD50":
        m5 = md_df.loc[eids, MD50].to_numpy(dtype=np.float32)
        m5 = np.nan_to_num(m5, nan=0.0)
        return np.hstack([fp, b8, m5])
    elif mode == "Cham26":
        ch = tab_df.loc[eids, BASE8 + CHAM26].to_numpy(dtype=np.float32)
        ch = np.nan_to_num(ch, nan=0.0)
        return np.hstack([fp, ch])
    raise ValueError(mode)

def calc_metrics(y, p, gids):
    ae = np.abs(p - y)
    se = (p - y) ** 2
    dfm = pd.DataFrame({"g": gids, "ae": ae, "se": se})
    g = dfm.groupby("g")
    return dict(
        mol_MAE=round(float(ae.mean()), 5),
        group_MAE=round(float(g["ae"].mean().mean()), 5),
        group_RMSE=round(float(np.sqrt(g["se"].mean().mean())), 5),
        mol_PSR07=round(float((ae <= 0.7).mean() * 100.0), 2),
        group_PSR07=round(float(g["ae"].apply(lambda s: (s <= 0.7).mean()).mean() * 100.0), 2),
        n_mol=int(len(y)),
        n_grp=int(dfm["g"].nunique()),
    )

t0 = time.time()
print("=== EXP 1: CatBoost_GW050_RMSE 2D vs Static3D / MD50 / Cham26 + S-set preds ===", flush=True)
cfgs = [
    ("CB_GW050_Base8", "Base8", 0.50),
    ("CB_GW025_Base8", "Base8", 0.25),
    ("CB_GW050_Static3D", "Static3D", 0.50),
    ("CB_GW050_MD50", "MD50", 0.50),
    ("CB_GW050_Cham26", "Cham26", 0.50),
]

preds_V = {c[0]: [] for c in cfgs}
preds_S = {c[0]: [] for c in cfgs}

for fold in FOLDS:
    fdir = BUNDLE14 / fold
    roles = pd.read_csv(fdir / "roles.csv")
    dev = pd.read_csv(fdir / "development.csv")
    dev_y = dict(zip(dev["entity_id"], dev["target_value"]))

    T_df = roles[roles["category"].isin(["T0", "T1", "T2"])].copy()
    S_df = roles[roles["category"] == "S"].copy()
    V_df_f = roles[roles["category"] == "V"].copy()

    T_eids = T_df["entity_id"].tolist()
    S_eids = S_df["entity_id"].tolist()
    V_eids = V_df_f["entity_id"].tolist()

    y_T = np.array([dev_y[e] for e in T_eids], dtype=np.float32)
    y_S = np.array([dev_y[e] for e in S_eids], dtype=np.float32)
    y_V = np.array([V_LABELS[e] for e in V_eids], dtype=np.float32)

    g_counts = T_df["group_id"].value_counts().to_dict()
    T_ng = np.array([g_counts[g] for g in T_df["group_id"]], dtype=np.float64)

    for name, mode, alpha in cfgs:
        X_T = get_X(T_eids, mode)
        X_S = get_X(S_eids, mode)
        X_V = get_X(V_eids, mode)
        w_T = T_ng ** (-alpha)
        w_T = w_T / w_T.mean()

        pS_seeds, pV_seeds = [], []
        for seed in SEEDS:
            m = CatBoostRegressor(
                iterations=2500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
                loss_function="RMSE", eval_metric="MAE", random_seed=seed,
                thread_count=16, verbose=0
            )
            m.fit(X_T, y_T, sample_weight=w_T, eval_set=(X_S, y_S), early_stopping_rounds=80, verbose=False)
            pS_seeds.append(m.predict(X_S))
            pV_seeds.append(m.predict(X_V))

        pS_mean = np.mean(pS_seeds, axis=0)
        pV_mean = np.mean(pV_seeds, axis=0)
        for e, g, yt, yp in zip(S_eids, S_df["group_id"], y_S, pS_mean):
            preds_S[name].append((fold, e, g, float(yt), float(yp)))
        for e, g, yt, yp in zip(V_eids, V_df_f["group_id"], y_V, pV_mean):
            preds_V[name].append((fold, e, g, float(yt), float(yp)))
    print(f"  Finished {fold} ({time.time()-t0:.1f}s)", flush=True)

exp1_summary = {}
for name, _, _ in cfgs:
    dfv = pd.DataFrame(preds_V[name], columns=["fold", "entity_id", "group_id", "y_true", "y_pred"])
    exp1_summary[name] = calc_metrics(dfv["y_true"].values, dfv["y_pred"].values, dfv["group_id"].values)
    print(f"  {name:20s}: {exp1_summary[name]}", flush=True)

print("\n=== EXP 2: Strictly S-fitted Simplex Ensemble (Zero V-leakage) ===", flush=True)
# Load S-set predictions for Chemprop & TabularResNet
s_deep = pd.read_csv(ROOT / "results" / "sota_deep_S.csv")
s_deep_m = s_deep.groupby(["fold", "entity_id", "group_id", "method"], as_index=False)["y_pred"].mean()
v_deep = pd.read_csv(ROOT / "results" / "sota_deep_V.csv")
v_deep_m = v_deep.groupby(["fold", "entity_id", "group_id", "method"], as_index=False)["y_pred"].mean()

# Build S and V tables for the 4 models that have S-set preds: CB_GW050, CB_GW025, Chemprop, TabularResNet
df_s50 = pd.DataFrame(preds_S["CB_GW050_Base8"], columns=["fold", "entity_id", "group_id", "y_true", "CB050"])
df_s25 = pd.DataFrame(preds_S["CB_GW025_Base8"], columns=["fold", "entity_id", "group_id", "y_true", "CB025"])
df_s_all = df_s50.merge(df_s25[["fold", "entity_id", "CB025"]], on=["fold", "entity_id"])
for meth, col in [("Chemprop_DMPNN_Cham26", "Chemprop"), ("TabularResNet_MultiCham_GW05", "ResNet")]:
    sub = s_deep_m[s_deep_m["method"] == meth][["fold", "entity_id", "y_pred"]].rename(columns={"y_pred": col})
    df_s_all = df_s_all.merge(sub, on=["fold", "entity_id"])

df_v50 = pd.DataFrame(preds_V["CB_GW050_Base8"], columns=["fold", "entity_id", "group_id", "y_true", "CB050"])
df_v25 = pd.DataFrame(preds_V["CB_GW025_Base8"], columns=["fold", "entity_id", "group_id", "y_true", "CB025"])
df_v_all = df_v50.merge(df_v25[["fold", "entity_id", "CB025"]], on=["fold", "entity_id"])
for meth, col in [("Chemprop_DMPNN_Cham26", "Chemprop"), ("TabularResNet_MultiCham_GW05", "ResNet")]:
    sub = v_deep_m[v_deep_m["method"] == meth][["fold", "entity_id", "y_pred"]].rename(columns={"y_pred": col})
    df_v_all = df_v_all.merge(sub, on=["fold", "entity_id"])

cols4 = ["CB050", "CB025", "Chemprop", "ResNet"]
s_fit_weights = {}
v_sfit_preds = []
for fold in FOLDS:
    sf = df_s_all[df_s_all["fold"] == fold]
    vf = df_v_all[df_v_all["fold"] == fold]
    P_S = sf[cols4].values
    y_S = sf["y_true"].values
    g_S = sf["group_id"].values
    # Group-weighted MAE objective on S
    g_cnt = pd.Series(g_S).value_counts().to_dict()
    w_S = np.array([1.0 / g_cnt[g] for g in g_S])
    w_S = w_S / w_S.sum()

    def obj(w):
        w = np.clip(w, 0, 1)
        w = w / w.sum()
        return float(np.sum(w_S * np.abs(P_S @ w - y_S)))

    res = minimize(obj, np.array([0.5, 0.15, 0.2, 0.15]), method="SLSQP",
                   bounds=[(0, 1)]*4, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    w_opt = np.clip(res.x, 0, 1)
    w_opt = w_opt / w_opt.sum()
    s_fit_weights[fold] = [round(float(x), 4) for x in w_opt]
    pV = vf[cols4].values @ w_opt
    for e, g, yt, yp in zip(vf["entity_id"], vf["group_id"], vf["y_true"], pV):
        v_sfit_preds.append((fold, e, g, float(yt), float(yp)))

df_vsfit = pd.DataFrame(v_sfit_preds, columns=["fold", "entity_id", "group_id", "y_true", "y_pred"])
exp2_summary = {
    "per_fold_S_weights": s_fit_weights,
    "mean_S_weights": [round(float(np.mean([s_fit_weights[f][i] for f in FOLDS])), 4) for i in range(4)],
    "S_fitted_4Way_V_metrics": calc_metrics(df_vsfit["y_true"].values, df_vsfit["y_pred"].values, df_vsfit["group_id"].values),
}
print("  S-fitted 4-way weights:", s_fit_weights, flush=True)
print("  S-fitted 4-way V metrics:", exp2_summary["S_fitted_4Way_V_metrics"], flush=True)

print("\n=== EXP 3: Cross-Source Holdout (Leave-Source-Out) ===", flush=True)
ctx_list = [pd.read_csv(BUNDLE14 / fold / "evaluation_context.csv") for fold in FOLDS]
ctx = pd.concat(ctx_list, ignore_index=True).drop_duplicates("entity_id")
ctx["y_true"] = ctx["entity_id"].map(V_LABELS)
print("  Total entities with paper_source:", len(ctx), "unique sources:", ctx["paper_source"].nunique(), flush=True)
top_src = ctx["paper_source"].value_counts().head(5).to_dict()
print("  Top sources:", top_src, flush=True)

splits = {
    "Train_TownsendKelly_Test_14Minority": (
        ctx["paper_source"].isin(["2020_Townsend", "2021_Kelly"]).values,
        (~ctx["paper_source"].isin(["2020_Townsend", "2021_Kelly"])).values
    ),
    "Leave_Townsend_Out": (
        (ctx["paper_source"] != "2020_Townsend").values,
        (ctx["paper_source"] == "2020_Townsend").values
    ),
    "Leave_Kelly_Out": (
        (ctx["paper_source"] != "2021_Kelly").values,
        (ctx["paper_source"] == "2021_Kelly").values
    ),
}

exp3_summary = {}
eids_all = ctx["entity_id"].tolist()
X_all_base8 = get_X(eids_all, "Base8")
y_all = ctx["y_true"].values
g_all = ctx["group_id"].values

for sname, (tr_mask, te_mask) in splits.items():
    X_tr, y_tr, g_tr = X_all_base8[tr_mask], y_all[tr_mask], g_all[tr_mask]
    X_te, y_te, g_te = X_all_base8[te_mask], y_all[te_mask], g_all[te_mask]
    g_cnt = pd.Series(g_tr).value_counts().to_dict()
    ng_tr = np.array([g_cnt[g] for g in g_tr], dtype=np.float64)
    w_gw = ng_tr ** (-0.5)
    w_gw = w_gw / w_gw.mean()

    res_split = {}
    for mname, alpha_use in [("CatBoost_Unw", 0.0), ("CatBoost_GW050", 0.5)]:
        preds = []
        w_use = w_gw if alpha_use > 0 else None
        for seed in SEEDS:
            m = CatBoostRegressor(
                iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
                loss_function="RMSE", random_seed=seed, thread_count=16, verbose=0
            )
            m.fit(X_tr, y_tr, sample_weight=w_use, verbose=False)
            preds.append(m.predict(X_te))
        res_split[mname] = calc_metrics(y_te, np.mean(preds, axis=0), g_te)

    # RF baseline on Base8+FP
    rf_preds = []
    for seed in SEEDS:
        rf = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=16)
        rf.fit(X_tr, y_tr)
        rf_preds.append(rf.predict(X_te))
    res_split["RF_2D"] = calc_metrics(y_te, np.mean(rf_preds, axis=0), g_te)

    exp3_summary[sname] = res_split
    print(f"  {sname}:", flush=True)
    for k, v in res_split.items():
        print(f"    {k:16s}: mol_MAE={v['mol_MAE']} group_MAE={v['group_MAE']} group_PSR07={v['group_PSR07']}% (n={v['n_mol']}, g={v['n_grp']})", flush=True)

out = {"exp1_cb_3d_md": exp1_summary, "exp2_s_fitted_ensemble": exp2_summary, "exp3_cross_source": exp3_summary}
with open(ROOT / "results" / "reviewer_defenses_summary.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nALL DONE in {time.time()-t0:.1f}s!", flush=True)
