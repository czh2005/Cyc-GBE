# Cyc-GBE: Group-Balanced Heterogeneous Ensembling for Cyclic Peptide PAMPA Permeability Prediction

Official code, scaffold-disjoint data splits, Supplementary Dataset S1, held-out predictions, and reproducibility scripts for:

> **Cyc-GBE: Group-Balanced Heterogeneous Ensembling for Cyclic Peptide PAMPA Permeability Prediction**  
> Zhenglin Xiang and Zhenghang Chen  
> School of Computer Science (National Pilot Software Engineering School), Beijing University of Posts and Telecommunications, Beijing 100876, China

---

## Overview

Large congeneric series heavily dominate cyclic peptide permeability datasets (in our 4,906-entity CycPeptMPDB cohort across 404 structure groups, the single largest series accounts for 22.4% of all molecules, whereas 206 singleton groups represent 51.0% of all scaffolds). Standard molecule-weighted training losses allow large families to dominate gradients and tree splits.

**Cyc-GBE** aligns model training and ensembling with **structure-group-weighted evaluation** through three pillars:
1. **Inverse-group-size weighting** ($w_i \propto n_{g(i)}^{-\alpha}$, $\alpha \in \{0.25, 0.5\}$) in second-order gradient-boosted trees (`CatBoost`) combined with **five-architecture heterogeneous ensembling** (`0.45 CatBoost_GW050 + 0.15 CatBoost_GW025 + 0.15 FullFT + 0.15 Chemprop D-MPNN + 0.10 TabularResNet`).
2. **Feature parsimony & representation–model matching**: compact 2D inputs (2,048-bit chiral Morgan fingerprint + 8 core RDKit descriptors) outperform 208-descriptor sets and raw 3D/MD concatenation across tree and neural baselines, while curated macrocycle & chameleonic delta descriptors (`Cham26`) provide orthogonal signal in deep graph (`Chemprop`) and residual tabular (`TabularResNet`) branches.
3. **Rigorous neural pruning & cross-source boundary analysis**: capacity-matched `HeadOnly` controls, end-to-end `FullFT`, few-shot adaptation ($k \in \{5, 10, 20\}$), and cross-source holdouts across 16 registered PAMPA sources.

---

## Key Benchmark Results (4,906 Cyclic Peptides, 404 Structure Groups, 3 Outer Folds × 3 Seeds)

| System | MAE_mol ↓ | MAE_grp ↓ | MAE_grp (w/o Max) ↓ | RMSE_grp ↓ | Pearson *r* ↑ | Spearman *ρ* ↑ | PSR@0.7_mol ↑ | PSR@0.7_grp ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPMP (600-epoch persistent Adam) | 0.45422 | 0.55403 | 0.55400 | 0.74368 | 0.4635 | 0.4475 | 79.74% | 72.83% |
| DeepGNN_2D | 0.47018 | 0.53197 | 0.53168 | 0.75178 | 0.3622 | 0.3314 | 78.62% | 73.93% |
| RF-208 (3-seed mean) | 0.44352 | 0.50338 | 0.50342 | 0.64304 | 0.5189 | 0.4883 | 82.69% | 75.46% |
| LightGBM (tuned, GW0.5) | 0.39339 | 0.41234 | 0.41212 | 0.51959 | 0.6285 | 0.5564 | 85.08% | 81.30% |
| XGBoost (FP+Desc8) | 0.39009 | 0.40239 | 0.40215 | 0.51575 | 0.6257 | 0.5536 | 84.86% | 82.57% |
| CatBoost (FP+Desc8, unweighted) | 0.38369 | 0.39671 | 0.39646 | 0.50698 | 0.6390 | 0.5618 | 85.73% | 83.88% |
| Adapter-MLP (*A*₁, frozen+adapter) | 0.40465 | 0.45744 | 0.45738 | 0.57749 | 0.6091 | 0.5394 | 85.06% | 78.15% |
| FullFT (end-to-end *F* + *P*) | 0.39627 | 0.42550 | 0.42534 | 0.53831 | 0.6210 | 0.5501 | 85.39% | 81.05% |
| Chemprop D-MPNN (+Cham26) | 0.41214 | 0.41787 | 0.41745 | 0.56471 | 0.5737 | 0.5097 | 83.29% | 81.46% |
| TabularResNet (GW0.5, +Cham26) | 0.42823 | 0.41392 | 0.41352 | 0.54511 | 0.5956 | 0.5211 | 81.72% | 82.33% |
| CatBoost_GW025_RMSE | 0.37920 | 0.38953 | 0.38928 | 0.49880 | 0.6470 | 0.5785 | 85.81% | 83.46% |
| CatBoost_GW050_RMSE | 0.38119 | 0.38899 | 0.38874 | 0.49858 | 0.6456 | 0.5784 | 86.02% | 84.12% |
| Cyc-GBE (*S*-fitted summary) | 0.38058 | **0.36358** | **0.36321** | **0.47455** | 0.6547 | 0.5756 | 85.65% | 85.85% |
| **Cyc-GBE (Fixed 5-Way)** | **0.37558** | 0.37267 | 0.37235 | 0.48050 | **0.6567** | **0.5885** | **86.59%** | **85.89%** |

- **Paired gain vs. CatBoost_GW050**: `-0.01632` group MAE (95% CI `[0.00792, 0.02465]`, winning on 235/404 = 58.17% of groups).
- **Paired gain vs. RF-208 (3-seed)**: `-0.13071` group MAE (95% CI `[0.10205, 0.16052]`, winning on 279/404 = 69.06% of groups).
- **Virtual screening hit rates**: Top-50 `100.0%`, Top-100 `99.0%` (`100.0%` at `>= -6.0`), Top-200 `95.5%`, Top-500 `83.0%` (`96.6%` at `>= -6.0`).

---

## Repository Structure

```text
Cyc-GBE/
├── README.md                              # Project documentation
├── LICENSE                                # MIT License (code) & data attribution notice
├── requirements.txt                       # Python dependencies
├── SHA256SUMS.txt                         # SHA-256 checksums for all data & result artifacts
├── data/
│   ├── Dataset_S1_predictions.csv         # Supplementary Dataset S1 (4,906 entities: labels, folds, groups, train means, Cyc-GBE / CatBoost_GW050 / RF-208 predictions)
│   ├── v_labels_4906.csv                  # Locked assessment labels, structure groups, group sizes, nearest-neighbor Tc
│   ├── all_models_4906_predictions.csv    # 3-seed mean held-out predictions for all benchmarked models
│   ├── cpmp600_gnn_predictions.csv        # 600-epoch CPMP & DeepGNN_2D per-seed predictions
│   ├── sota_tabular_26.csv                # 26 curated macrocycle & chameleonic delta features (Cham26)
│   └── splits/
│       └── fold{0,1,2}/                   # Exact outer-fold & inner-fold (T0, T1, T2, S, V) group-disjoint assignments, protocol & schema JSONs
├── results/
│   ├── final_paper_stats.json             # Headline statistics & paired bootstrap CIs
│   ├── final_stitch_summary.json          # Tuned LightGBM, CatBoost 3D/MD controls, S-fitted & cross-source summaries
│   ├── reviewer_defenses_summary.json     # Cross-source holdouts & sensitivity checks
│   ├── cpmp600_gnn_summary.json           # 600-epoch CPMP & DeepGNN_2D summary
│   ├── ablations_summary.json             # Capacity-matched HeadOnly, FullFT, internal modality ablations
│   ├── gbdt_summary.json                  # GBDT Desc8 vs. Desc208 summary
│   ├── sota_gbdt_summary.json             # Group-weighted GBDT alpha sweep
│   ├── sota_rmse_cham_summary.json        # CatBoost RMSE + Cham26 summary
│   ├── sota_deep_summary.json             # Chemprop D-MPNN & TabularResNet summary
│   ├── fewshot_3d_summary.json            # Few-shot (k=5,10,20) & 3D/MD controls
│   └── noise_ceiling.json                 # Repeat-measurement analysis (6,922 records, 50 repeat entities)
└── scripts/
    ├── verify_paper_metrics.py            # One-command reproduction of Table 1, Table 2, Q², Top-k, and 10,000-draw stratified bootstrap CIs
    ├── extract_sota_features.py           # Extract 26 macrocycle & chameleonic delta descriptors
    ├── exp_ablations.py                   # Dual-expert neural ablations (HeadOnly_Wider315, HeadOnly_3Layer154, A1, FullFT, F-only, P-only, F+P208)
    ├── exp_gbdt.py                        # XGBoost / LightGBM / CatBoost (Desc8 vs. Desc208)
    ├── sota_gbdt.py                       # Inverse-group-size weighted GBDT sweep
    ├── sota_rmse_cham.py                  # Group-weighted CatBoost RMSE & chameleonic controls
    ├── sota_chemprop_resnet.py            # Chemprop D-MPNN & TabularResNet training
    ├── exp_cpmp_gnn.py                    # 600-epoch persistent-Adam CPMP & DeepGNN_2D training
    ├── exp_fewshot_3d.py                  # Few-shot scaffold adaptation & 3D/MD controls
    ├── exp_reviewer_defenses.py           # Cross-source holdouts & S-fitted ensemble fitting
    ├── stitch_tree.py                     # Sparse-fingerprint-tuned LightGBM & CatBoost 3D/MD controls
    └── stitch_torch.py                    # Deep-model cross-source holdout evaluation
```

---

## Quick Start: Reproduce Paper Metrics in <5 Seconds

1. Install lightweight verification dependencies:
```bash
pip install numpy pandas scipy
```

2. Run the verification script:
```bash
python scripts/verify_paper_metrics.py
```

This verifies directly from `data/Dataset_S1_predictions.csv`, `data/all_models_4906_predictions.csv`, and `data/cpmp600_gnn_predictions.csv`:
- All Table 1 metrics (`MAE_mol`, `MAE_grp`, `MAE_grp w/o Max`, `RMSE_grp`, Pearson *r*, Spearman *ρ*, `PSR@0.7_mol`, `PSR@0.7_grp`, held-out *Q*²)
- 10,000-draw stratified structure-group bootstrap 95% CIs (`seed = 20261211`) and 404-group win rates
- Table 2 stratified errors (Singleton / Medium / Large, Far *T*c < 0.8 / Near *T*c ≥ 0.8)
- Virtual screening Top-50 / Top-100 / Top-200 / Top-500 hit rates

---

## Full Model Retraining

To re-run model training from scratch, install the full dependencies (`requirements.txt`; note that `chemprop==1.6.1` and `rdkit` are best installed in a dedicated conda environment with PyTorch + CUDA):

```bash
pip install -r requirements.txt
export CYC_GBE_ROOT=$(pwd)   # Optional; defaults to repository root
```

Upstream experimental records originate from **CycPeptMPDB** (Li et al., *J. Chem. Inf. Model.* 2023, DOI: `10.1021/acs.jcim.2c01573`, snapshot 22 October 2026). All exact outer-fold and inner-fold group assignments (`T0`, `T1`, `T2`, `S`, `V`) are provided in `data/splits/fold{0,1,2}/`.

---

## License & Attribution

- **Code**: Released under the [MIT License](LICENSE).
- **Data**: Derived splits, descriptors, and predictions are derived from public experimental records in [CycPeptMPDB](https://cycpeptmpdb.com/) and are provided strictly for academic research and reproducibility. Please cite CycPeptMPDB alongside this work.

---

## Citation

If you use **Cyc-GBE**, its scaffold-disjoint splits, or Supplementary Dataset S1 in your research, please cite:

```bibtex
@article{xiang2026cycgbe,
  title   = {Cyc-GBE: Group-Balanced Heterogeneous Ensembling for Cyclic Peptide PAMPA Permeability Prediction},
  author  = {Xiang, Zhenglin and Chen, Zhenghang},
  year    = {2026},
  note    = {School of Computer Science, Beijing University of Posts and Telecommunications}
}
```
