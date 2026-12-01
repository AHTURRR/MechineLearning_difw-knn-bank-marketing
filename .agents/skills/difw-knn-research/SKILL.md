---
name: difw-knn-research
description: Master research governance, anti-leakage protocol, mathematical specification, and academic integrity guide for the Domain-Informed Feature-Weighted K-Nearest Neighbors (DIFW-KNN) study on UCI Bank Marketing (bank-full.csv). Use whenever developing DIFW-KNN code, running baselines/comparators/ablation/sensitivity/LIME, auditing claims, or drafting/revising the scientific manuscript.
---

# DIFW-KNN Research Direction & Governance Skill

Single source of truth derived from the **Master Document Penelitian DIFW-KNN** for keeping code, experiments, and manuscript strictly aligned and scientifically defensible.

## 1. Locked Identity & Scope

- **Method Name:** **DIFW-KNN** (*Domain-Informed Feature-Weighted K-Nearest Neighbors*).
- **Working Title (EN):** *Development of a Domain-Informed Feature-Weighted K-Nearest Neighbors Algorithm Using Mixed-Type Distance and Cost-Sensitive Decision for Bank Marketing Classification*.
- **Working Title (ID):** *Pengembangan Algoritma K-Nearest Neighbors Berbobot Fitur Berbasis Domain Menggunakan Mixed-Type Distance dan Cost-Sensitive Decision untuk Klasifikasi Bank Marketing*.
- **Locked Dataset:** UCI Bank Marketing — `bank-full.csv` (Dataset ID `222`, DOI `https://doi.org/10.24432/C5K306`), `45,211` rows, `16` raw predictors + binary target `y` (`yes = 1`: `5,289` / `11.7%`; `no = 0`: `39,922` / `88.3%`; imbalance ratio `7.55:1`).
- **Prediction-Time Scenario:** Pre-call targeting — **exclude `duration`** from all primary models (any `duration` experiment must be isolated as a separate sensitivity check and never used for pre-call claims). Explicitly document assumptions for `campaign`, `day`, `month`, and `"unknown"` categories.
- **Domain Feature Engineering (`pdays`):** Decompose sentinel `pdays = -1` into binary `previously_contacted` (`1` if `pdays != -1`, else `0`) and continuous `pdays_recency` (`0` when not contacted), yielding `16` engineered domain features.

## 2. Hard Anti-Leakage & Experimental Protocol

Follow every rule in order on every experiment:

1. **Split First:** Stratified `80:20` split (`36,168` Training/Dev vs `9,043` Hold-out Test) before fitting any transformer.
2. **Training-Fold-Only Fitting:** Fit scalers, quantile ranges ($Q_{95}-Q_{05}$), imputers, encoders, `pdays` statistics, triplet sampling, feature weight optimization, hyperparameter tuning, threshold selection, and probability calibration **exclusively** inside training/development folds (5-Fold Stratified CV).
3. **Single-Use Hold-out Test:** Lock the `9,043` Hold-out Test set; evaluate once after locking all hyperparameters, weights, and thresholds.
4. **Fair Comparison:** All ablations (`E0`–`E5`) and external comparators (`Logistic Regression`, `Decision Tree`, `Random Forest`, `SVM`, `XGBoost`) must share the exact same split, positive label (`yes = 1`), and leak-free preprocessing protocol. Record random seeds and library versions.
5. **Mandatory Metrics:** Report `Accuracy`, `Precision (yes)`, `Recall (yes)`, `F1 (yes)`, `PR-AUC`, `ROC-AUC`, `MCC`, `G-Mean`, `Balanced Accuracy`, `Expected Cost`, `Confusion Matrix (TP, TN, FP, FN)`, `Runtime`, `Memory`, plus uncertainty (`95% Bootstrap CI` / fold variance).

## 3. Academic Integrity & Claim Guardrails

Apply these boundaries to every report, notebook, and manuscript section:

- **Evidence-Only Claims:** State only metrics verified from executed code on `bank-full.csv`. Separate *decisions*, *methodological proposals*, *unverified literature notes*, and *verified experimental results*.
- **Bounded Novelty:** Frame novelty as the **integrated pipeline** (mixed-type dissimilarity + class-balanced triplet-supervised continuous feature weights + distance-weighted local probability + cost-sensitive decision + systematic ablation `E0`–`E5` on leak-free `bank-full.csv`), never as "first in the world" or component-level invention.
- **No Cross-Paper Score Ranking:** Never rank DIFW-KNN directly against reported scores from other papers (different dataset variants, `duration` inclusion, splits, or resampling).
- **Mathematical Precision:**
  - Describe `Mixed-Type Dissimilarity` as an operational dissimilarity (clipped weighted sum does not automatically guarantee the triangle inequality).
  - Describe KNN's `local probability` as a *local weighted score* unless explicitly calibrated on validation data.
  - State `cost ratios` ($C_{FP}:C_{FN}$) as experimental simulation scenarios (not actual bank financial costs) and accompany them with sensitivity analysis.
- **Explainability Honesty:** Present both favorable and error cases (`TP`, `FP`, `FN`, `TN`) in LIME; never claim feature weights or LIME prove causality; never equate global triplet weights with local LIME attributions.

## 4. Reference Pointers (Load on Demand)

- **Formulas, Pseudocode, Module Contracts, Unit Tests & Ablation/Comparator Spec:** Read [`references/master_spec_and_math.md`](references/master_spec_and_math.md) when implementing/auditing algorithms, adding external comparators (`LR`, `DT`, `RF`, `SVM`, `XGBoost`), or running sensitivity/calibration checks.
- **15-Paper Literature Matrix, 4 Closest Studies, DOIs, Manuscript Structure & Risks:** Read [`references/literature_and_manuscript.md`](references/literature_and_manuscript.md) when writing/revising `Introduction`, `Related Work`, `Limitations`, `References`, or auditing the manuscript checklist.
