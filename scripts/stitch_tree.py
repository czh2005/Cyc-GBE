import os

import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

ROOT = Path(os.environ.get("CYC_GBE_ROOT", str(Path(__file__).resolve().parent.parent)))
BUNDLE14 = ROOT / "bundle" / "20261114"
FOLDS = ("fold0", "fold1", "fold2")
SEEDS = (42, 2024, 2026)

v_df = pd.read_csv(ROOT / "v_labels_4906.csv")
V_LABELS = dict(zip(v_df["entity_id"], v_df["experimental_logPapp"]))
MAX_GRP = v_df["group_id"].value_counts().index[0]

fps_npz = np.load(ROOT / "sota_fps.npz")
FP_IDX = {e: i for i, e in enumerate(list(fps_npz["entity_ids"]))}
FP_R2 = fps_npz["fp_r2"].astype(np.float32)

tab_df = pd.read_csv(ROOT / "sota_tabular_26.csv").set_index("entity_id")
md_df = pd.read_csv(ROOT / "md_3d_features.csv").set_index("entity_id")

BASE8 = ["MolWt", "ExactMolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "Charge"]
STATIC3D = ["计算_静态3D_PSA_水", "计算_静态3D_PSA_氯仿"]
MD50 = list(md_df.columns)
ALL26 = list(tab_df.columns)

def build_X(ids, mode, med=None):
    fp = FP_R2[[FP_IDX[e] for e in ids]]
    if mode == "Base8":
        t = tab_df.loc[ids, BASE8].to_numpy(dtype=np.float32)
    elif mode == "Static3D":
        t = np.hstack([tab_df.loc[ids, BASE8].to_numpy(dtype=np.float32),
                       md_df.loc[ids, STATIC3D].to_numpy(dtype=np.float32)])
    elif mode == "MD50":
        t = np.hstack([tab_df.loc[ids, BASE8].to_numpy(dtype=np.float32),
                       md_df.loc[ids, MD50].to_numpy(dtype=np.float32)])
    elif mode == "Cham26":
        t = tab_df.loc[ids, ALL26].to_numpy(dtype=np.float32)
    else:
        raise ValueError(mode)
    if med is None:
        med = np.nanmedian(t, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
    inds = np.isnan(t)
    if inds.any():
        t[inds] = np.take(med, np.where(inds)[1])
    return np.hstack([fp, t]), med

def full_metrics(y, p, gids):
    ae = np.abs(p - y)
    se = (p - y) ** 2
    dfm = pd.DataFrame({"g": gids, "ae": ae, "se": se})
    g = dfm.groupby("g")
    nomax = dfm["g"] != MAX_GRP
    g_nomax = dfm[nomax].groupby("g")["ae"].mean().mean() if nomax.any() else float("nan")
    order = np.argsort(-p)
    top100_55 = float((y[order[:100]] >= -5.5).mean() * 100) if len(y) >= 100 else float("nan")
    top100_60 = float((y[order[:100]] >= -6.0).mean() * 100) if len(y) >= 100 else float("nan")
    top500_60 = float((y[order[:500]] >= -6.0).mean() * 100) if len(y) >= 500 else float("nan")
    return dict(
        mol_MAE=round(float(ae.mean()), 5),
        group_MAE=round(float(g["ae"].mean().mean()), 5),
        group_MAE_woMax=round(float(g_nomax), 5),
        group_RMSE=round(float(np.sqrt(g["se"].mean().mean())), 5),
        pearson_r=round(float(pearsonr(y, p)[0]), 4),
        spearman_rho=round(float(spearmanr(y, p)[0]), 4),
        mol_PSR07=round(float((ae <= 0.7).mean() * 100.0), 2),
        group_PSR07=round(float(g["ae"].apply(lambda s: (s <= 0.7).mean()).mean() * 100.0), 2),
        top100_55=round(top100_55, 1),
        top100_60=round(top100_60, 1),
        top500_60=round(top500_60, 1),
        n_mol=int(len(y)),
        n_grp=int(dfm["g"].nunique()),
    )

t0 = time.time()
cb_cfgs = [
    ("CB_GW050_Base8", "Base8", 0.50),
    ("CB_GW025_Base8", "Base8", 0.25),
    ("CB_GW050_Static3D", "Static3D", 0.50),
    ("CB_GW050_MD50", "MD50", 0.50),
    ("CB_GW050_Cham26", "Cham26", 0.50),
]
lgb_cfgs = [
    ("LGBM_Tuned_Unw", "Base8", 0.0),
    ("LGBM_Tuned_GW050", "Base8", 0.50),
]
preds_V = {c[0]: [] for c in cb_cfgs + lgb_cfgs}
preds_S = {c[0]: [] for c in cb_cfgs + lgb_cfgs}

for fold in FOLDS:
    fdir = BUNDLE14 / fold
    roles = pd.read_csv(fdir / "roles.csv")
    dev = pd.read_csv(fdir / "development.csv")
    dev_y = dict(zip(dev["entity_id"], dev["target_value"]))
    groups = dict(zip(roles["entity_id"], roles["group_id"]))

    T_df = roles[roles["category"].isin(["T0", "T1", "T2"])]
    S_df = roles[roles["category"] == "S"]
    V_df_f = roles[roles["category"] == "V"]
    T_ids, S_ids, V_ids = T_df["entity_id"].tolist(), S_df["entity_id"].tolist(), V_df_f["entity_id"].tolist()
    y_T = np.array([dev_y[e] for e in T_ids], dtype=np.float32)
    y_S = np.array([dev_y[e] for e in S_ids], dtype=np.float32)
    y_V = np.array([V_LABELS[e] for e in V_ids], dtype=np.float32)
    grp_counts = T_df["group_id"].value_counts().to_dict()

    for name, mode, alpha in cb_cfgs:
        XT, med = build_X(T_ids, mode)
        XS, _ = build_X(S_ids, mode, med)
        XV, _ = build_X(V_ids, mode, med)
        sw = np.ones(len(T_ids), dtype=np.float32) if alpha == 0 else np.array([1.0 / (grp_counts[groups[e]] ** alpha) for e in T_ids], dtype=np.float32)
        sw /= sw.mean()
        pS_s, pV_s = [], []
        for seed in SEEDS:
            mdl = CatBoostRegressor(iterations=2500, learning_rate=0.04, depth=6, random_seed=seed, thread_count=8, verbose=False)
            mdl.fit(XT, y_T, sample_weight=sw, eval_set=(XS, y_S), early_stopping_rounds=60, verbose=False)
            pS_s.append(mdl.predict(XS)); pV_s.append(mdl.predict(XV))
        for e, yt, yp in zip(S_ids, y_S, np.mean(pS_s, axis=0)):
            preds_S[name].append((fold, e, groups[e], float(yt), float(yp)))
        for e, yt, yp in zip(V_ids, y_V, np.mean(pV_s, axis=0)):
            preds_V[name].append((fold, e, groups[e], float(yt), float(yp)))

    XT, med = build_X(T_ids, "Base8")
    XS, _ = build_X(S_ids, "Base8", med)
    XV, _ = build_X(V_ids, "Base8", med)
    for name, mode, alpha in lgb_cfgs:
        sw = np.ones(len(T_ids), dtype=np.float32) if alpha == 0 else np.array([1.0 / (grp_counts[groups[e]] ** alpha) for e in T_ids], dtype=np.float32)
        sw /= sw.mean()
        pS_s, pV_s = [], []
        for seed in SEEDS:
            mdl = lgb.LGBMRegressor(
                n_estimators=2500, learning_rate=0.03, num_leaves=31, min_child_samples=5,
                colsample_bytree=0.3, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                random_state=seed, n_jobs=8, verbose=-1
            )
            mdl.fit(XT, y_T, sample_weight=sw, eval_set=[(XS, y_S)],
                    callbacks=[lgb.early_stopping(60, verbose=False)])
            pS_s.append(mdl.predict(XS)); pV_s.append(mdl.predict(XV))
        for e, yt, yp in zip(S_ids, y_S, np.mean(pS_s, axis=0)):
            preds_S[name].append((fold, e, groups[e], float(yt), float(yp)))
        for e, yt, yp in zip(V_ids, y_V, np.mean(pV_s, axis=0)):
            preds_V[name].append((fold, e, groups[e], float(yt), float(yp)))
    print(f"  Finished {fold} ({time.time()-t0:.1f}s)", flush=True)

part1_summary = {}
for name in list(preds_V.keys()):
    dfv = pd.DataFrame(preds_V[name], columns=["fold", "entity_id", "group_id", "y_true", "y_pred"])
    part1_summary[name] = full_metrics(dfv["y_true"].values, dfv["y_pred"].values, dfv["group_id"].values)
    print(f"  {name:20s}: mol={part1_summary[name]['mol_MAE']} grp={part1_summary[name]['group_MAE']} rmse={part1_summary[name]['group_RMSE']} psr_g={part1_summary[name]['group_PSR07']}%", flush=True)

# Part 2: Strictly S-Fitted 5-Way Cyc-GBE (balanced 0.5*grp + 0.5*mol)
s_deep = pd.read_csv(ROOT / "results" / "sota_deep_S.csv").groupby(["fold", "entity_id", "group_id", "method"], as_index=False)["y_pred"].mean()
v_deep = pd.read_csv(ROOT / "results" / "sota_deep_V.csv").groupby(["fold", "entity_id", "group_id", "method"], as_index=False)["y_pred"].mean()
ft_S = pd.read_csv(ROOT / "results" / "fullft_S.csv")
ft_V = pd.read_csv(ROOT / "results" / "fullft_V.csv")

def assemble_5(pred_dict, deep_df, ft_df):
    base = pd.DataFrame(pred_dict["CB_GW050_Base8"], columns=["fold", "entity_id", "group_id", "y_true", "CB050"])
    sub25 = pd.DataFrame(pred_dict["CB_GW025_Base8"], columns=["fold", "entity_id", "group_id", "y_true", "CB025"])[["fold", "entity_id", "CB025"]]
    base = base.merge(sub25, on=["fold", "entity_id"]).merge(ft_df[["fold", "entity_id", "FullFT"]], on=["fold", "entity_id"])
    for meth, col in [("Chemprop_DMPNN_Cham26", "Chemprop"), ("TabularResNet_MultiCham_GW05", "ResNet")]:
        sub = deep_df[deep_df["method"] == meth][["fold", "entity_id", "y_pred"]].rename(columns={"y_pred": col})
        base = base.merge(sub, on=["fold", "entity_id"])
    return base

df_S5 = assemble_5(preds_S, s_deep, ft_S)
df_V5 = assemble_5(preds_V, v_deep, ft_V)
cols5 = ["CB050", "CB025", "FullFT", "Chemprop", "ResNet"]

sfit_weights = {}
v_sfit_rows = []
for fold in FOLDS:
    sf = df_S5[df_S5["fold"] == fold]
    vf = df_V5[df_V5["fold"] == fold]
    PS, yS, gS = sf[cols5].values, sf["y_true"].values, sf["group_id"].values
    g_cnt = pd.Series(gS).value_counts().to_dict()
    w_grp = np.array([1.0 / g_cnt[g] for g in gS]); w_grp /= w_grp.sum()
    w_mol = np.ones(len(yS)) / len(yS)
    w_bal = 0.5 * w_grp + 0.5 * w_mol

    def obj(w):
        w = np.clip(w, 0, 1); w /= w.sum()
        return float(np.sum(w_bal * np.abs(PS @ w - yS)))

    res = minimize(obj, np.array([0.4, 0.15, 0.15, 0.15, 0.15]), method="SLSQP",
                   bounds=[(0, 1)]*5, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    w_opt = np.clip(res.x, 0, 1); w_opt /= w_opt.sum()
    sfit_weights[fold] = [round(float(x), 4) for x in w_opt]
    pV = vf[cols5].values @ w_opt
    for e, g, yt, yp in zip(vf["entity_id"], vf["group_id"], vf["y_true"], pV):
        v_sfit_rows.append((fold, e, g, float(yt), float(yp)))

df_vs5 = pd.DataFrame(v_sfit_rows, columns=["fold", "entity_id", "group_id", "y_true", "y_pred"])
sfit5_metrics = full_metrics(df_vs5["y_true"].values, df_vs5["y_pred"].values, df_vs5["group_id"].values)

df_cb50 = pd.DataFrame(preds_V["CB_GW050_Base8"], columns=["fold", "entity_id", "group_id", "y_true", "y_pred"])
g_s5 = df_vs5.assign(ae=np.abs(df_vs5["y_pred"] - df_vs5["y_true"])).groupby(["fold", "group_id"], as_index=False)["ae"].mean()
g_cb = df_cb50.assign(ae=np.abs(df_cb50["y_pred"] - df_cb50["y_true"])).groupby(["fold", "group_id"], as_index=False)["ae"].mean()
m = g_s5.merge(g_cb, on=["fold", "group_id"], suffixes=("_s5", "_cb"))
diff = m["ae_cb"].values - m["ae_s5"].values
rng = np.random.default_rng(42)
fdiffs = [m.loc[m["fold"]==fk, "ae_cb"].values - m.loc[m["fold"]==fk, "ae_s5"].values for fk in FOLDS]
boots = np.array([sum(fd[rng.integers(0, len(fd), len(fd))].sum() for fd in fdiffs) / len(m) for _ in range(10000)])
lo, hi = np.percentile(boots, [2.5, 97.5])
part2_summary = {
    "members": cols5,
    "per_fold_weights": sfit_weights,
    "mean_weights": [round(float(np.mean([sfit_weights[f][i] for f in FOLDS])), 4) for i in range(5)],
    "metrics": sfit5_metrics,
    "vs_CB_GW050": {"mean_gain": round(float(diff.mean()), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "win_rate_pct": round(float((diff > 0).mean()*100), 2), "wins": int((diff > 0).sum())}
}
print("  S-Fitted 5-Way weights:", sfit_weights, flush=True)
print("  S-Fitted 5-Way metrics:", sfit5_metrics, flush=True)
print("  S-Fitted 5-Way vs CB_GW050:", part2_summary["vs_CB_GW050"], flush=True)

# Part 3: Cross-source holdout with FullFT & Cyc-GBE
ctx = pd.concat([pd.read_csv(BUNDLE14 / f / "evaluation_context.csv") for f in FOLDS], ignore_index=True).drop_duplicates("entity_id")
ctx["y_true"] = ctx["entity_id"].map(V_LABELS)
eids_all = ctx["entity_id"].tolist()
X_all, _ = build_X(eids_all, "Base8")
y_all = ctx["y_true"].values
g_all = ctx["group_id"].values
ft_cs = np.load(ROOT / "results" / "fullft_cross_source.npz")

splits = {
    "Train_TownsendKelly_Test_14Minority": (ctx["paper_source"].isin(["2020_Townsend", "2021_Kelly"]).values, (~ctx["paper_source"].isin(["2020_Townsend", "2021_Kelly"])).values),
    "Leave_Townsend_Out": ((ctx["paper_source"] != "2020_Townsend").values, (ctx["paper_source"] == "2020_Townsend").values),
    "Leave_Kelly_Out": ((ctx["paper_source"] != "2021_Kelly").values, (ctx["paper_source"] == "2021_Kelly").values),
}
part3_summary = {}
for sname, (tr_m, te_m) in splits.items():
    X_tr, y_tr, g_tr = X_all[tr_m], y_all[tr_m], g_all[tr_m]
    X_te, y_te, g_te = X_all[te_m], y_all[te_m], g_all[te_m]
    g_cnt = pd.Series(g_tr).value_counts().to_dict()
    w50 = np.array([1.0 / (g_cnt[g] ** 0.5) for g in g_tr]); w50 /= w50.mean()
    w25 = np.array([1.0 / (g_cnt[g] ** 0.25) for g in g_tr]); w25 /= w25.mean()
    p_unw, p_50, p_25, p_xgb = [], [], [], []
    for seed in SEEDS:
        for plist, w in [(p_unw, None), (p_50, w50), (p_25, w25)]:
            m = CatBoostRegressor(iterations=1200, learning_rate=0.04, depth=6, random_seed=seed, thread_count=8, verbose=False)
            m.fit(X_tr, y_tr, sample_weight=w, verbose=False)
            plist.append(m.predict(X_te))
        xm = xgb.XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.5, random_state=seed, n_jobs=8)
        xm.fit(X_tr, y_tr); p_xgb.append(xm.predict(X_te))
    m_unw, m_50, m_25, m_xgb, m_ft = np.mean(p_unw, 0), np.mean(p_50, 0), np.mean(p_25, 0), np.mean(p_xgb, 0), ft_cs[sname]
    m_ens = 0.45 * m_50 + 0.15 * m_25 + 0.20 * m_xgb + 0.20 * m_ft
    m_ens_unw = 0.50 * m_unw + 0.25 * m_xgb + 0.25 * m_ft
    part3_summary[sname] = {
        "CatBoost_Unw": full_metrics(y_te, m_unw, g_te),
        "CatBoost_GW050": full_metrics(y_te, m_50, g_te),
        "FullFT": full_metrics(y_te, m_ft, g_te),
        "Cyc_GBE_2D": full_metrics(y_te, m_ens, g_te),
        "Unw_Ensemble": full_metrics(y_te, m_ens_unw, g_te),
    }
    print(f"  {sname}:", flush=True)
    for k, v in part3_summary[sname].items():
        print(f"    {k:16s}: mol={v['mol_MAE']} grp={v['group_MAE']} psr_g={v['group_PSR07']}%", flush=True)

out = {"part1_exact_cb_lgbm": part1_summary, "part2_s_fitted_5way": part2_summary, "part3_cross_source_full": part3_summary}
with open(ROOT / "results" / "final_stitch_summary.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"ALL TREE/STITCH DONE in {time.time()-t0:.1f}s!", flush=True)
