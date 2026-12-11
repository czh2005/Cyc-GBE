#!/usr/bin/env python3
"""
verify_paper_metrics.py

Directly reproduces the headline benchmark metrics, leave-largest-group-out checks,
held-out Q^2, stratified MAE (Table 2), virtual screening Top-k hit rates, and
10,000-draw stratified structure-group bootstrap 95% confidence intervals reported in:

    Zhenglin Xiang and Zhenghang Chen,
    "Cyc-GBE: Group-Balanced Heterogeneous Ensembling for Cyclic Peptide PAMPA
     Permeability Prediction"

Requires only numpy, pandas, and scipy.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def compute_metrics(df: pd.DataFrame, pred_col: str, y_col: str = "experimental_logPapp") -> dict:
    y = df[y_col].to_numpy(dtype=float)
    p = df[pred_col].to_numpy(dtype=float)
    err = np.abs(p - y)
    sq_err = (p - y) ** 2

    tmp = pd.DataFrame({
        "group_id": df["group_id"].values,
        "err": err,
        "sq_err": sq_err,
        "psr07": (err <= 0.7).astype(float),
    })
    grp = tmp.groupby("group_id", sort=False).mean()

    # Leave-largest-group-out (exclude the 1,098-molecule series)
    grp_counts = df.groupby("group_id").size()
    max_gid = grp_counts.idxmax()
    grp_wo_max = grp.drop(index=max_gid)

    out = {
        "MAE_mol": float(err.mean()),
        "MAE_grp": float(grp["err"].mean()),
        "MAE_grp_wo_Max": float(grp_wo_max["err"].mean()),
        "RMSE_grp": float(np.sqrt(grp["sq_err"].mean())),
        "Pearson_r": float(pearsonr(y, p)[0]),
        "Spearman_rho": float(spearmanr(y, p)[0]),
        "PSR07_mol": float((err <= 0.7).mean() * 100.0),
        "PSR07_grp": float(grp["psr07"].mean() * 100.0),
    }

    if "fold_train_mean" in df.columns:
        ref = df["fold_train_mean"].to_numpy(dtype=float)
        denom_mol = np.sum((y - ref) ** 2)
        out["Q2_mol"] = float(1.0 - np.sum(sq_err) / denom_mol)
        w = 1.0 / df.groupby("group_id")["group_id"].transform("count").to_numpy(dtype=float)
        out["Q2_grp"] = float(1.0 - np.sum(w * sq_err) / np.sum(w * (y - ref) ** 2))

    return out


def stratified_group_bootstrap(
    df: pd.DataFrame,
    base_col: str,
    prop_col: str,
    y_col: str = "experimental_logPapp",
    fold_col: str = "outer_fold",
    n_draws: int = 10000,
    seed: int = 20261211,
) -> dict:
    """Stratified structure-group bootstrap preserving each outer fold's group count."""
    tmp = pd.DataFrame({
        "fold": df[fold_col].values,
        "group_id": df["group_id"].values,
        "diff": np.abs(df[base_col].to_numpy(float) - df[y_col].to_numpy(float))
                - np.abs(df[prop_col].to_numpy(float) - df[y_col].to_numpy(float)),
    })
    grp = tmp.groupby(["fold", "group_id"], sort=True)["diff"].mean().reset_index()

    point_diff = float(grp["diff"].mean())
    n_wins = int((grp["diff"] > 0).sum())
    n_groups = len(grp)

    rng = np.random.default_rng(seed)
    fold_arrays = [g["diff"].to_numpy(dtype=float) for _, g in grp.groupby("fold", sort=True)]
    totals = np.zeros(n_draws, dtype=float)
    for arr in fold_arrays:
        k = len(arr)
        idx = rng.integers(0, k, size=(n_draws, k))
        totals += arr[idx].sum(axis=1)
    boot_means = totals / n_groups
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "delta_MAE_grp": point_diff,
        "CI95_lo": float(ci_lo),
        "CI95_hi": float(ci_hi),
        "wins": n_wins,
        "n_groups": n_groups,
        "win_rate_pct": float(100.0 * n_wins / n_groups),
    }


def virtual_screening_hits(df: pd.DataFrame, pred_col: str, y_col: str = "experimental_logPapp") -> dict:
    ranked = df.sort_values([pred_col, "entity_id"], ascending=[False, True]).reset_index(drop=True)
    res = {}
    for k in [50, 100, 200, 500]:
        top = ranked.iloc[:k][y_col]
        res[f"Top{k}_ge_-5.5"] = float((top >= -5.5).mean() * 100.0)
        res[f"Top{k}_ge_-6.0"] = float((top >= -6.0).mean() * 100.0)
    return res


def main() -> None:
    ds1 = pd.read_csv(DATA_DIR / "Dataset_S1_predictions.csv")
    df_all = pd.read_csv(DATA_DIR / "all_models_4906_predictions.csv")
    df_cpmp = pd.read_csv(DATA_DIR / "cpmp600_gnn_predictions.csv")

    print("=" * 88)
    print("1. Verification from Supplementary Dataset S1 (N = 4,906 entities, 404 structure groups)")
    print("=" * 88)
    for label, col in [
        ("RF-208 (3-seed mean)", "pred_RF208_3seed_mean"),
        ("CatBoost_GW050_RMSE", "pred_CatBoost_GW050_RMSE"),
        ("Cyc-GBE (Fixed 5-Way)", "pred_Cyc_GBE_fixed"),
    ]:
        m = compute_metrics(ds1, col)
        print(
            f"{label:24s} | MAE_mol={m['MAE_mol']:.5f} | MAE_grp={m['MAE_grp']:.5f} "
            f"| w/o Max={m['MAE_grp_wo_Max']:.5f} | RMSE_grp={m['RMSE_grp']:.5f} "
            f"| r={m['Pearson_r']:.4f} | rho={m['Spearman_rho']:.4f} "
            f"| PSR_mol={m['PSR07_mol']:.2f}% | PSR_grp={m['PSR07_grp']:.2f}% "
            f"| Q2_mol={m['Q2_mol']:.5f} | Q2_grp={m['Q2_grp']:.5f}"
        )

    print("\n" + "=" * 88)
    print("2. Paired Stratified Structure-Group Bootstrap (10,000 draws, seed = 20261211)")
    print("=" * 88)
    for label, base_col in [
        ("Cyc-GBE vs. CatBoost_GW050", "pred_CatBoost_GW050_RMSE"),
        ("Cyc-GBE vs. RF-208 (3-seed)", "pred_RF208_3seed_mean"),
    ]:
        b = stratified_group_bootstrap(ds1, base_col, "pred_Cyc_GBE_fixed")
        print(
            f"{label:28s} | delta={b['delta_MAE_grp']:+.5f} "
            f"| 95% CI [{b['CI95_lo']:+.5f}, {b['CI95_hi']:+.5f}] "
            f"| wins={b['wins']}/{b['n_groups']} ({b['win_rate_pct']:.2f}%)"
        )

    print("\n" + "=" * 88)
    print("3. Virtual Screening Top-k Hit Rates (Cyc-GBE Fixed 5-Way)")
    print("=" * 88)
    hits = virtual_screening_hits(ds1, "pred_Cyc_GBE_fixed")
    for k in [50, 100, 200, 500]:
        print(
            f"Top-{k:<3d} | logPapp >= -5.5: {hits[f'Top{k}_ge_-5.5']:5.1f}% "
            f"| logPapp >= -6.0: {hits[f'Top{k}_ge_-6.0']:5.1f}%"
        )

    print("\n" + "=" * 88)
    print("4. Stratified Group MAE (Table 2, Cyc-GBE Fixed 5-Way)")
    print("=" * 88)
    ds1_err = ds1.assign(abs_err=np.abs(ds1["pred_Cyc_GBE_fixed"] - ds1["experimental_logPapp"]))
    for name, mask in [
        ("Singleton (n = 1)", ds1_err["group_size"] == 1),
        ("Medium (2 <= n <= 10)", (ds1_err["group_size"] >= 2) & (ds1_err["group_size"] <= 10)),
        ("Large (n > 10)", ds1_err["group_size"] > 10),
        ("Far (Tc < 0.8)", ds1_err["nearest_train_Tc"] < 0.8),
        ("Near (Tc >= 0.8)", ds1_err["nearest_train_Tc"] >= 0.8),
    ]:
        sub = ds1_err[mask]
        gmae = sub.groupby("group_id")["abs_err"].mean().mean()
        print(f"{name:24s} | n_mols={len(sub):4d} | n_grps={sub['group_id'].nunique():3d} | MAE_grp={gmae:.5f}")

    print("\n" + "=" * 88)
    print("5. Full Table 1 Models from all_models_4906_predictions.csv + cpmp600_gnn_predictions.csv")
    print("=" * 88)
    df_all_ren = df_all.rename(columns={"y_true": "experimental_logPapp"})
    for label, col in [
        ("XGBoost (FP+Desc8)", "XGBoost_FP_Desc8"),
        ("CatBoost (unweighted)", "CatBoost_FP_Desc8"),
        ("Adapter-MLP (A1)", "A1_verify"),
        ("FullFT (end-to-end F+P)", "FullFT"),
        ("Chemprop D-MPNN (+Cham26)", "Chemprop_DMPNN_Cham26"),
        ("TabularResNet (GW0.5)", "TabularResNet_MultiCham_GW05"),
        ("CatBoost_GW025_RMSE", "CatBoost_R2_Desc8_GW025_RMSE"),
        ("CatBoost_GW050_RMSE", "CatBoost_R2_Desc8_GW050_RMSE"),
        ("Blend_3Way", "Blend_3Way"),
        ("Cyc-GBE (Fixed 5-Way)", "Blend_5Way_v2"),
    ]:
        m = compute_metrics(df_all_ren, col)
        print(f"{label:28s} | MAE_mol={m['MAE_mol']:.5f} | MAE_grp={m['MAE_grp']:.5f} | PSR_grp={m['PSR07_grp']:.2f}%")

    for method in ["CPMP_600", "DeepGNN_2D"]:
        sub = df_cpmp[df_cpmp["method"] == method]
        mean_df = sub.groupby(["entity_id", "group_id"], as_index=False).agg(
            experimental_logPapp=("y_true", "first"),
            y_pred=("y_pred", "mean"),
        )
        m = compute_metrics(mean_df, "y_pred")
        print(f"{method:28s} | MAE_mol={m['MAE_mol']:.5f} | MAE_grp={m['MAE_grp']:.5f} | PSR_grp={m['PSR07_grp']:.2f}%")


if __name__ == "__main__":
    main()
