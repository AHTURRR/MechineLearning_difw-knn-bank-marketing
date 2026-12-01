"""Stage 12: DIFW-KNN v2 Ablation, 5-Fold Nested CV Optimization, & Hold-out Evaluation.

Evaluates 4 leak-free algorithmic upgrades for DIFW-KNN v2 on the locked 80:20 split
(36,168 Training/Dev 5-Fold CV vs 9,043 Hold-out Test):
  - Upgrade 1: Signed-Log transform on skewed numeric features (balance, campaign, previous)
  - Upgrade 2: Smoothed Hybrid Value Difference Metric (HVDM) for categorical features
  - Upgrade 3: 2-Round Iterative Local-Context Triplet Weight Learning
  - Upgrade 4: Adaptive Local-Bandwidth Exponential Kernel

Strictly selects the winning DIFW-KNN v2 hyperparameters and decision thresholds
exclusively inside 5-Fold Stratified CV, then evaluates ONCE on the 9,043 Hold-out
Test set with 1,000-sample Bootstrap 95% CI.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cost_sensitive_decision import CostSensitiveDecisionRule, compute_optimal_threshold
from src.difw_knn_v2 import (
    HybridVDMMixedMetric,
    fit_iterative_triplet_weights_v2,
    predict_proba_v2,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "difw_knn_v2"
REPORT_PATH = PROJECT_ROOT / "Laporan_DIFW_KNN_v2.md"

RANDOM_STATE = 42
TAU_GRID = np.round(np.arange(0.35, 0.705, 0.005), 4)
K_GRID = [31, 51, 71, 91, 111]
KERNEL_GRID: list[tuple[str, float]] = [
    ("power", 0.5),
    ("power", 1.0),
    ("adaptive_exp", 1.5),
    ("adaptive_exp", 2.5),
    ("adaptive_exp", 4.0),
]
N_TRIPLETS = 24000
N_BOOT = 1000


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute all mandatory metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    g_mean = float(np.sqrt(tpr * tnr))
    cs = CostSensitiveDecisionRule(c_fp=1.0, c_fn=5.0)
    mean_cost = float((cs.c_fp * fp + cs.c_fn * fn) / len(y_true))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_yes": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_yes": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_yes": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "g_mean": g_mean,
        "mean_cost": mean_cost,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_boot: int = N_BOOT,
    seed: int = RANDOM_STATE,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ["accuracy", "balanced_accuracy", "precision_yes", "recall_yes", "f1_yes", "pr_auc", "roc_auc", "mcc", "g_mean", "mean_cost"]
    samples = {k: np.empty(n_boot, dtype=np.float64) for k in keys}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = compute_metrics(y_true[idx], y_prob[idx], threshold)
        for k in keys:
            samples[k][b] = m[k]
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in samples.items()}


def nested_cv_best_tau(y_true: np.ndarray, oof_probs: np.ndarray, fold_ids: np.ndarray) -> tuple[float, float]:
    """Unbiased nested-CV accuracy with tau tuned on 4 folds and evaluated on 1 fold."""
    accs = []
    for fid in sorted(int(f) for f in np.unique(fold_ids)):
        val_m = fold_ids == fid
        tr_m = ~val_m
        preds = (oof_probs[tr_m, None] >= TAU_GRID[None, :]).astype(int)
        best_tau = float(TAU_GRID[int(np.argmax((preds == y_true[tr_m, None]).mean(axis=0)))])
        accs.append(float(accuracy_score(y_true[val_m], (oof_probs[val_m] >= best_tau).astype(int))))
    preds_all = (oof_probs[:, None] >= TAU_GRID[None, :]).astype(int)
    locked_tau = float(TAU_GRID[int(np.argmax((preds_all == y_true[:, None]).mean(axis=0)))])
    return float(np.mean(accs)), locked_tau


def evaluate_variant_cv(
    variant_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    fold_ids: np.ndarray,
    alpha_vdm: float,
    use_signed_log: bool,
    n_rounds: int,
    margin: float = 0.40,
    reg_lambda: float = 0.15,
) -> tuple[list[dict[str, Any]], dict[tuple[int, str, float], np.ndarray]]:
    """Run leak-free 5-fold CV for a given DIFW-KNN v2 architectural variant."""
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))
    max_k = max(K_GRID)
    tau_cs = compute_optimal_threshold(c_fp=1.0, c_fn=5.0)

    oof_store: dict[tuple[int, str, float], np.ndarray] = {
        (k, kern, param): np.zeros(len(y_train), dtype=np.float64)
        for k in K_GRID
        for (kern, param) in KERNEL_GRID
    }

    for fid in unique_folds:
        val_mask = fold_ids == fid
        tr_mask = ~val_mask
        X_tr = X_train.loc[tr_mask].reset_index(drop=True)
        y_tr = y_train[tr_mask]
        X_va = X_train.loc[val_mask].reset_index(drop=True)

        metric = HybridVDMMixedMetric(
            alpha_vdm=alpha_vdm,
            vdm_smoothing_m=20.0,
            use_signed_log=use_signed_log,
        ).fit(X_tr, y_tr)
        enc_tr = metric.transform(X_tr)
        enc_va = metric.transform(X_va)

        w, _ = fit_iterative_triplet_weights_v2(
            enc=enc_tr,
            y=y_tr,
            metric=metric,
            margin=margin,
            reg_lambda=reg_lambda,
            n_rounds=n_rounds,
            n_triplets=N_TRIPLETS,
            random_state=RANDOM_STATE + fid,
        )
        top_d, top_i = metric.top_k_search(enc_va, enc_tr, weights=w, max_k=max_k)

        val_idx = np.where(val_mask)[0]
        for k in K_GRID:
            for kern, param in KERNEL_GRID:
                oof_store[(k, kern, param)][val_idx] = predict_proba_v2(
                    y_tr, top_d, top_i, k=k, kernel=kern, param=param
                )

    rows: list[dict[str, Any]] = []
    for k in K_GRID:
        for kern, param in KERNEL_GRID:
            oof_p = oof_store[(k, kern, param)]
            m_std = compute_metrics(y_train, oof_p, threshold=0.50)
            m_cs = compute_metrics(y_train, oof_p, threshold=tau_cs)
            nested_acc, locked_tau = nested_cv_best_tau(y_train, oof_p, fold_ids)
            rows.append(
                {
                    "variant": variant_name,
                    "alpha_vdm": alpha_vdm,
                    "use_signed_log": use_signed_log,
                    "n_rounds": n_rounds,
                    "margin": margin,
                    "reg_lambda": reg_lambda,
                    "k": k,
                    "kernel": kern,
                    "kernel_param": param,
                    "oof_pr_auc": m_std["pr_auc"],
                    "oof_roc_auc": m_std["roc_auc"],
                    "oof_acc_tau50": m_std["accuracy"],
                    "nested_cv_acc_opt_tau": nested_acc,
                    "locked_tau_acc": locked_tau,
                    "oof_f1_tau50": m_std["f1_yes"],
                    "oof_mcc_tau50": m_std["mcc"],
                    "oof_f1_cs5": m_cs["f1_yes"],
                    "oof_mcc_cs5": m_cs["mcc"],
                    "oof_recall_cs5": m_cs["recall_yes"],
                    "oof_acc_cs5": m_cs["accuracy"],
                    "oof_mean_cost_cs5": m_cs["mean_cost"],
                }
            )
    return rows, oof_store


def main() -> None:
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train_split.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_split.csv")
    folds_df = pd.read_csv(PROCESSED_DIR / "train_cv_folds.csv")

    feature_cols = [c for c in train_df.columns if c != "y"]
    X_train = train_df[feature_cols].copy()
    y_train = train_df["y"].to_numpy(dtype=int)
    X_test = test_df[feature_cols].copy()
    y_test = test_df["y"].to_numpy(dtype=int)
    fold_ids = folds_df["fold_id"].to_numpy(dtype=int)

    # Progressive v2 architectural variants (all evaluated strictly on 5-Fold CV)
    variants = [
        ("v1_baseline_ref", 0.0, False, 1),
        ("v2_A_signed_log", 0.0, True, 1),
        ("v2_B_hvdm_050", 0.50, True, 1),
        ("v2_C_hvdm_075", 0.75, True, 1),
        ("v2_D_hvdm_100", 1.00, True, 1),
        ("v2_E_hvdm075_iter2", 0.75, True, 2),
        ("v2_F_hvdm050_iter2", 0.50, True, 2),
    ]

    all_rows: list[dict[str, Any]] = []
    for v_name, alpha_vdm, use_slog, n_rnd in variants:
        tv = time.perf_counter()
        v_rows, _ = evaluate_variant_cv(
            variant_name=v_name,
            X_train=X_train,
            y_train=y_train,
            fold_ids=fold_ids,
            alpha_vdm=alpha_vdm,
            use_signed_log=use_slog,
            n_rounds=n_rnd,
        )
        all_rows.extend(v_rows)
        best_v = max(v_rows, key=lambda r: r["oof_pr_auc"])
        best_acc_v = max(v_rows, key=lambda r: r["nested_cv_acc_opt_tau"])
        print(
            f"[Stage 12] {v_name:20s} ({time.perf_counter()-tv:5.1f}s) | "
            f"Best PR-AUC={best_v['oof_pr_auc']:.4f} (ROC={best_v['oof_roc_auc']:.4f}, F1_cs5={best_v['oof_f1_cs5']:.4f}, k={best_v['k']}, {best_v['kernel']}={best_v['kernel_param']}) | "
            f"Best NestedAcc={best_acc_v['nested_cv_acc_opt_tau']:.4f} (tau={best_acc_v['locked_tau_acc']:.3f})",
            flush=True,
        )

    cv_df = pd.DataFrame(all_rows).sort_values(["oof_pr_auc", "oof_f1_cs5"], ascending=False)
    cv_df.to_csv(OUTPUT_DIR / "difw_knn_v2_cv_ablation.csv", index=False)

    # Lock winner strictly from 5-Fold CV (highest PR-AUC, which optimizes ranking quality across both Std & CS regimes)
    winner = cv_df.iloc[0].to_dict()
    print("\n[Stage 12] Locked DIFW-KNN v2 Winner from 5-Fold CV:", flush=True)
    print(json.dumps(winner, indent=2), flush=True)

    # Refit winner on full 36,168 training set and evaluate ONCE on 9,043 Hold-out Test set
    t_fit = time.perf_counter()
    full_metric = HybridVDMMixedMetric(
        alpha_vdm=float(winner["alpha_vdm"]),
        vdm_smoothing_m=20.0,
        use_signed_log=bool(winner["use_signed_log"]),
    ).fit(X_train, y_train)
    enc_tr_full = full_metric.transform(X_train)
    enc_te_full = full_metric.transform(X_test)
    w_full, _ = fit_iterative_triplet_weights_v2(
        enc=enc_tr_full,
        y=y_train,
        metric=full_metric,
        margin=float(winner["margin"]),
        reg_lambda=float(winner["reg_lambda"]),
        n_rounds=int(winner["n_rounds"]),
        n_triplets=N_TRIPLETS,
        random_state=RANDOM_STATE,
    )
    fit_sec = time.perf_counter() - t_fit

    t_pred = time.perf_counter()
    top_d_te, top_i_te = full_metric.top_k_search(
        enc_te_full, enc_tr_full, weights=w_full, max_k=int(winner["k"])
    )
    test_probs = predict_proba_v2(
        y_train,
        top_d_te,
        top_i_te,
        k=int(winner["k"]),
        kernel=str(winner["kernel"]),
        param=float(winner["kernel_param"]),
    )
    predict_sec = time.perf_counter() - t_pred

    # Save learned v2 feature weights
    weights_df = pd.DataFrame(
        {
            "feature": list(full_metric.feature_names_),
            "weight": w_full,
            "weight_pct": w_full * 100.0,
        }
    ).sort_values("weight", ascending=False)
    weights_df.to_csv(OUTPUT_DIR / "difw_knn_v2_feature_weights.csv", index=False)

    # Evaluate Hold-out Test on 3 locked regimes (Standard tau=0.50, CV MaxAcc tau*, Cost-Sensitive 5:1)
    tau_cs = compute_optimal_threshold(c_fp=1.0, c_fn=5.0)
    tau_acc = float(winner["locked_tau_acc"])

    regimes = [
        ("DIFW-KNN v2 (Standard tau=0.50)", 0.50),
        (f"DIFW-KNN v2 (CV MaxAcc tau={tau_acc:.3f})", tau_acc),
        ("DIFW-KNN v2 (Cost-Sensitive 5:1)", tau_cs),
    ]
    holdout_rows: list[dict[str, Any]] = []
    for label, tau in regimes:
        m = compute_metrics(y_test, test_probs, threshold=tau)
        ci = bootstrap_ci(y_test, test_probs, threshold=tau, n_boot=N_BOOT)
        holdout_rows.append(
            {
                "model": label,
                "threshold": round(tau, 4),
                "fit_sec": round(fit_sec, 3),
                "predict_sec": round(predict_sec, 3),
                **m,
                "accuracy_ci95": f"[{ci['accuracy'][0]:.4f}, {ci['accuracy'][1]:.4f}]",
                "f1_ci95": f"[{ci['f1_yes'][0]:.4f}, {ci['f1_yes'][1]:.4f}]",
                "pr_auc_ci95": f"[{ci['pr_auc'][0]:.4f}, {ci['pr_auc'][1]:.4f}]",
                "roc_auc_ci95": f"[{ci['roc_auc'][0]:.4f}, {ci['roc_auc'][1]:.4f}]",
                "mcc_ci95": f"[{ci['mcc'][0]:.4f}, {ci['mcc'][1]:.4f}]",
                "cost_reduction_vs_e0_pct": round((1.0 - m["mean_cost"] / 0.48534778281543733) * 100.0, 2),
            }
        )

    holdout_df = pd.DataFrame(holdout_rows)
    holdout_df.to_csv(OUTPUT_DIR / "difw_knn_v2_holdout_summary.csv", index=False)

    with open(OUTPUT_DIR / "difw_knn_v2_winner.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "winner_cv": winner,
                "holdout_regimes": holdout_rows,
                "total_runtime_sec": round(time.perf_counter() - t0, 2),
            },
            f,
            indent=2,
        )

    # Write concise Markdown report
    r_std, r_acc, r_cs = holdout_rows
    lines = [
        "# LAPORAN EKSPERIMEN PENGEMBANGAN `DIFW-KNN v2`",
        "",
        "**Modul:** `src/difw_knn_v2.py` | **Skrip:** `src/12_difw_knn_v2_experiment.py`  ",
        "**Protokol:** 100% bebas kebocoran data (*leak-free*) pada split terkunci `80:20` (`36.168` 5-Fold CV vs `9.043` Hold-out Test, tanpa `duration`).",
        "",
        "## 1. Peningkatan Arsitektur `DIFW-KNN v2` dibanding `v1`",
        "1. **Signed-Log Transform** (`sign(x) * log1p(|x|)`) pada fitur numerik sangat menceng (`balance`, `campaign`, `previous`) sebelum normalisasi interkuantil `Q95 - Q05`.",
        "2. **Hybrid Value Difference Metric (HVDM)** untuk fitur kategorikal dengan *m-estimate smoothing* ($m_0 = 20$) yang dihitung eksklusif pada fold latih.",
        "3. **2-Round Iterative Local-Context Triplet Weight Learning** (penambangan triplet tahap 2 di ruang bobot hasil tahap 1).",
        "4. **Adaptive Local-Bandwidth Exponential Kernel** ($\\alpha_i = \\exp(-\\beta d_i / d_k)$).",
        "",
        "## 2. Konfigurasi Pemenang dari 5-Fold CV",
        f"- **Variant:** `{winner['variant']}` (`alpha_vdm={winner['alpha_vdm']}`, `use_signed_log={winner['use_signed_log']}`, `n_rounds={winner['n_rounds']}`)",
        f"- **k:** `{int(winner['k'])}` | **Kernel:** `{winner['kernel']}` (`param={winner['kernel_param']}`)",
        f"- **CV OOF PR-AUC:** `{winner['oof_pr_auc']:.4f}` | **CV OOF ROC-AUC:** `{winner['oof_roc_auc']:.4f}`",
        "",
        "## 3. Perbandingan Final pada Hold-out Test Set (`9.043` Baris)",
        "",
        "| Model | Threshold | Accuracy (95% CI) | Recall (`yes`) | F1 (`yes`) | PR-AUC | ROC-AUC | MCC | Cost Red. vs E0 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **{r_std['model']}** | `{r_std['threshold']:.4f}` | **`{r_std['accuracy']:.4f}`** `{r_std['accuracy_ci95']}` | `{r_std['recall_yes']:.4f}` | `{r_std['f1_yes']:.4f}` | **`{r_std['pr_auc']:.4f}`** | **`{r_std['roc_auc']:.4f}`** | `{r_std['mcc']:.4f}` | `{r_std['cost_reduction_vs_e0_pct']:.2f}%` |",
        f"| **{r_acc['model']}** | `{r_acc['threshold']:.4f}` | **`{r_acc['accuracy']:.4f}`** `{r_acc['accuracy_ci95']}` | `{r_acc['recall_yes']:.4f}` | `{r_acc['f1_yes']:.4f}` | `{r_acc['pr_auc']:.4f}` | `{r_acc['roc_auc']:.4f}` | `{r_acc['mcc']:.4f}` | `{r_acc['cost_reduction_vs_e0_pct']:.2f}%` |",
        f"| **{r_cs['model']}** | `{r_cs['threshold']:.4f}` | `{r_cs['accuracy']:.4f}` `{r_cs['accuracy_ci95']}` | **`{r_cs['recall_yes']:.4f}`** | **`{r_cs['f1_yes']:.4f}`** | **`{r_cs['pr_auc']:.4f}`** | **`{r_cs['roc_auc']:.4f}`** | **`{r_cs['mcc']:.4f}`** | **`{r_cs['cost_reduction_vs_e0_pct']:.2f}%`** |",
        "| `E3` DIFW-KNN v1 (Standard) | `0.5000` | `0.8968` `[0.8907, 0.9027]` | `0.2297` | `0.3425` | `0.4479` | `0.7888` | `0.3528` | `4.47%` |",
        "| `E5` DIFW-KNN v1 (Cost 5:1) | `0.1667` | `0.8628` `[0.8558, 0.8694]` | `0.5302` | `0.4748` | `0.4479` | `0.7888` | `0.3998` | `26.43%` |",
        "| `HistGradientBoosting (GBDT)` (Std) | `0.5000` | `0.8967` | `0.2476` | `0.3594` | `0.4737` | `0.8071` | `0.3601` | `6.17%` |",
        "| `HistGradientBoosting (GBDT)` (5:1) | `0.1667` | `0.8642` | `0.5699` | `0.4955` | `0.4737` | `0.8071` | `0.4234` | `30.54%` |",
        "",
        f"Total waktu eksekusi: `{time.perf_counter() - t0:.1f}` detik.",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"\n[Stage 12] Completed in {time.perf_counter()-t0:.1f}s!", flush=True)
    for r in holdout_rows:
        print(
            f"  {r['model']:38s} | Acc={r['accuracy']:.4f} {r['accuracy_ci95']} | "
            f"Rec={r['recall_yes']:.4f} | F1={r['f1_yes']:.4f} | PR-AUC={r['pr_auc']:.4f} | "
            f"ROC-AUC={r['roc_auc']:.4f} | MCC={r['mcc']:.4f} | CostRed={r['cost_reduction_vs_e0_pct']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
