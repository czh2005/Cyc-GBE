<div align="center">

# Cyc-GBE

**Group-Balanced Heterogeneous Ensembling for Cyclic Peptide PAMPA Permeability Prediction**

[![License: MIT](https://img.shields.io/badge/License-MIT-4EAC97.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3886C2.svg)](requirements.txt)
[![Cohort](https://img.shields.io/badge/Cohort-4%2C906%20peptides%20%C2%B7%20404%20groups-86C6B8.svg)](data/Dataset_S1_predictions.csv)
[![Group MAE](https://img.shields.io/badge/Group%20MAE-0.3727%20(Fixed)%20%7C%200.3636%20(S--fitted)-E38DB3.svg)](#benchmark-performance)
[![Reproducible](https://img.shields.io/badge/Verify-5s%20script-FBB88E.svg)](#quick-start)

Zhenglin Xiang & Zhenghang Chen  
*School of Computer Science, Beijing University of Posts and Telecommunications*

[Overview](#overview) · [Benchmark Performance](#benchmark-performance) · [Quick Start](#quick-start) · [Structure](#repository-structure) · [Citation](#citation)

</div>

---

## Overview

Cyclic peptide permeability datasets are heavily skewed toward a few congeneric families (the largest series accounts for **22.4%** of molecules, whereas **206 singletons** make up **51.0%** of all 404 structure groups). **Cyc-GBE** aligns training and ensembling with **structure-group-weighted evaluation** across three scaffold-disjoint outer folds and three random seeds:

- **Group-Balanced Heterogeneous Ensembling**: combines inverse-group-size weighted CatBoost ($w_i \propto n_{g(i)}^{-\alpha}$) with fully fine-tuned dual-expert MLP (`FullFT`), `Chemprop D-MPNN`, and `TabularResNet`.
- **Feature Parsimony & Representation Matching**: compact 2D inputs (2,048-bit chiral Morgan FP + 8 core RDKit descriptors) outperform 208-descriptor sets and raw 3D/MD concatenation on tree and MLP models, while curated macrocycle/chameleonic deltas (`Cham26`) add orthogonal signal in deep graph and tabular branches.
- **Verified Robustness**: achieves **0.37267** group MAE (**0.37235** after excluding the 1,098-molecule series), **85.89%** group PSR@0.7, and **99.0%–100.0%** Top-100 virtual screening hit rates.

<p align="center">
  <img src="assets/fig2_overview.png" alt="Cyc-GBE Framework Overview" width="96%">
  <br>
  <em><b>Figure 1.</b> Scaffold-disjoint three-fold protocol and the five-member Cyc-GBE heterogeneous ensemble.</em>
</p>

---

## Benchmark Performance

Evaluated across **4,906 cyclic peptides / 404 structure groups** (3 outer folds × 3 seeds). Bold marks the best value per column.

| System | MAE_mol ↓ | MAE_grp ↓ | w/o Max ↓ | RMSE_grp ↓ | Pearson *r* ↑ | Spearman *ρ* ↑ | PSR@0.7_grp ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPMP (600-epoch persistent Adam) | 0.45422 | 0.55403 | 0.55400 | 0.74368 | 0.4635 | 0.4475 | 72.83% |
| DeepGNN_2D | 0.47018 | 0.53197 | 0.53168 | 0.75178 | 0.3622 | 0.3314 | 73.93% |
| RF-208 (3-seed mean) | 0.44352 | 0.50338 | 0.50342 | 0.64304 | 0.5189 | 0.4883 | 75.46% |
| Adapter-MLP (*A*₁, frozen+adapter) | 0.40465 | 0.45744 | 0.45738 | 0.57749 | 0.6091 | 0.5394 | 78.15% |
| FullFT (end-to-end *F* + *P*) | 0.39627 | 0.42550 | 0.42534 | 0.53831 | 0.6210 | 0.5501 | 81.05% |
| Chemprop D-MPNN (+Cham26) | 0.41214 | 0.41787 | 0.41745 | 0.56471 | 0.5737 | 0.5097 | 81.46% |
| TabularResNet (GW0.5, +Cham26) | 0.42823 | 0.41392 | 0.41352 | 0.54511 | 0.5956 | 0.5211 | 82.33% |
| LightGBM (tuned, GW0.5) | 0.39339 | 0.41234 | 0.41212 | 0.51959 | 0.6285 | 0.5564 | 81.30% |
| XGBoost (FP+Desc8) | 0.39009 | 0.40239 | 0.40215 | 0.51575 | 0.6257 | 0.5536 | 82.57% |
| CatBoost_GW050_RMSE | 0.38119 | 0.38899 | 0.38874 | 0.49858 | 0.6456 | 0.5784 | 84.12% |
| Cyc-GBE (*S*-fitted summary) | 0.38058 | **0.36358** | **0.36321** | **0.47455** | 0.6547 | 0.5756 | 85.85% |
| **Cyc-GBE (Fixed 5-Way)** | **0.37558** | 0.37267 | 0.37235 | 0.48050 | **0.6567** | **0.5885** | **85.89%** |

> **Paired 10,000-draw stratified bootstrap**: Cyc-GBE reduces group MAE by **0.01632** vs. `CatBoost_GW050` (95% CI `[0.00792, 0.02465]`, **58.17%** group wins) and by **0.13071** vs. `RF-208` (95% CI `[0.10205, 0.16052]`, **69.06%** group wins).

<p align="center">
  <img src="assets/fig3_calibration_psr.png" alt="Calibration, PSR Curves, and Regime MAE" width="96%">
  <br>
  <em><b>Figure 2.</b> Parity & 10-decile calibration, group-weighted PSR across tolerances τ, and regime MAE vs. the CycPeptMPDB repeat-measurement reference (0.492 log units).</em>
</p>

<p align="center">
  <img src="assets/fig4_stratification.png" alt="Model Progression and Stratification" width="96%">
  <br>
  <em><b>Figure 3.</b> Stepwise model progression and stratified group MAE across scaffold sizes (singletons, medium, large) and nearest-neighbor Morgan Tanimoto similarity (T<sub>c</sub>).</em>
</p>

---

## Quick Start

Reproduce all headline tables, leave-largest-group-out checks, held-out *Q*², Top-*k* hit rates, and 10,000-draw stratified bootstrap CIs in **<5 seconds**:

```bash
git clone https://github.com/czh2005/Cyc-GBE.git
cd Cyc-GBE
pip install numpy pandas scipy
python scripts/verify_paper_metrics.py
```

For full model retraining (CatBoost / XGBoost / LightGBM / PyTorch / Chemprop), install `requirements.txt` and optionally set `CYC_GBE_ROOT=$(pwd)`.

---

## Repository Structure

```text
Cyc-GBE/
├── assets/                   # Figures rendered in README
├── data/
│   ├── Dataset_S1_predictions.csv       # Supplementary Dataset S1 (4,906 entities)
│   ├── all_models_4906_predictions.csv  # 3-seed mean predictions for all benchmarked models
│   ├── cpmp600_gnn_predictions.csv      # 600-epoch CPMP & DeepGNN_2D predictions
│   ├── sota_tabular_26.csv              # 26 curated macrocycle & chameleonic delta features
│   └── splits/fold{0,1,2}/              # Exact T0/T1/T2/S/V scaffold-disjoint split files
├── results/                  # Complete JSON summaries (main, ablations, cross-source, noise)
├── scripts/                  # Training, ablation, cross-source & verification scripts
├── SHA256SUMS.txt            # SHA-256 checksums for all data & result files
├── requirements.txt          # Python dependencies
└── LICENSE                   # MIT License (code) + CycPeptMPDB attribution
```

---

## Citation & License

Code is released under the [MIT License](LICENSE). Derived splits and predictions originate from [CycPeptMPDB](https://cycpeptmpdb.com/) (Li et al., *J. Chem. Inf. Model.* 2023, DOI: `10.1021/acs.jcim.2c01573`, 22 Oct 2026 snapshot).

```bibtex
@article{xiang2026cycgbe,
  title   = {Cyc-GBE: Group-Balanced Heterogeneous Ensembling for Cyclic Peptide PAMPA Permeability Prediction},
  author  = {Xiang, Zhenglin and Chen, Zhenghang},
  year    = {2026},
  note    = {School of Computer Science, Beijing University of Posts and Telecommunications}
}
```
