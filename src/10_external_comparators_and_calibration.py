"""Stage 10: Probability Calibration, Cost-Ratio Sensitivity, and External Comparators.

Implements the remaining Master Document (Sec. 9.6, 11.2, 12, 13.2) requirements
under the exact same leak-free 80:20 split (36,168 Train / 9,043 Hold-out Test):
  1. 5-Fold OOF Probability Calibration for DIFW-KNN (E5): Platt Scaling & Isotonic
     Regression fitted strictly on Training OOF probabilities, evaluated on Hold-out
     Test with Brier Score, ECE (10 bins), Balanced Accuracy, and cost scenarios
     (1:1, 3:1, 4:1, 5:1).
  2. External Comparator Benchmark (Master Document Sec. 11.2):
     Logistic Regression, Decision Tree, Random Forest, Linear SVM (Calibrated),
     and XGBoost (or HistGradientBoosting GBDT fallback when xgboost is absent),
     evaluated at both tau=0.50 and tau=0.1667 (5:1) with Runtime & Peak Memory (MB).
  3. Publication figures and Stage 10 Markdown report.
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_knn import compute_classification_metrics
from src.difw_knn import DIFWKNNClassifier
from src.preprocessing import BaselineEuclideanPreprocessor

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CV_DIR = PROJECT_ROOT / "outputs" / "cv_tuning"
FINAL_DIR = PROJECT_ROOT / "outputs" / "final_evaluation"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "external_comparators"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORT_PATH = PROJECT_ROOT / "Laporan_External_Comparators_Calibration_DIFW_KNN.md"

RANDOM_STATE = 42
C_FP = 1.0
C_FN = 5.0


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
        }
    )


def df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with uniform bins on [0, 1]."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (prob >= lo) & (prob <= hi)
        else:
            mask = (prob >= lo) & (prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_bin = float(np.mean(y_true[mask]))
            conf_bin = float(np.mean(prob[mask]))
            ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def evaluate_prob_vector(
    y_true: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    c_fp: float = C_FP,
    c_fn: float = C_FN,
) -> dict[str, float]:
    """Compute complete Master Document Sec. 12 metrics."""
    m = compute_classification_metrics(y_true, prob, threshold=threshold)
    y_pred = (prob >= threshold).astype(np.int64)
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    brier = float(brier_score_loss(y_true, np.clip(prob, 0.0, 1.0)))
    ece = expected_calibration_error(y_true, np.clip(prob, 0.0, 1.0), n_bins=10)
    mean_cost = (c_fp * m["fp"] + c_fn * m["fn"]) / float(len(y_true))
    return {
        "accuracy": float(m["accuracy"]),
        "balanced_accuracy": bal_acc,
        "precision_yes": float(m["precision_yes"]),
        "recall_yes": float(m["recall_yes"]),
        "f1_yes": float(m["f1_yes"]),
        "pr_auc": float(m["pr_auc"]),
        "roc_auc": float(m["roc_auc"]),
        "mcc": float(m["mcc"]),
        "g_mean": float(m["g_mean"]),
        "mean_cost": float(mean_cost),
        "brier_score": brier,
        "ece_10bins": ece,
    }


def compute_oof_e5_probabilities(
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    fold_ids: np.ndarray,
    cfg_e5: dict[str, Any],
) -> np.ndarray:
    """Compute leak-free 5-fold OOF probabilities for locked E5 configuration."""
    oof_probs = np.zeros(len(y_train), dtype=np.float64)
    for fold in sorted(np.unique(fold_ids)):
        tr_mask = fold_ids != fold
        va_mask = fold_ids == fold
        clf = DIFWKNNClassifier(
            k=int(cfg_e5["k"]),
            neighbor_weights=str(cfg_e5["neighbor_weights"]),
            distance_power_q=float(cfg_e5["q"]),
            learn_feature_weights=True,
            use_cost_sensitive=True,
            c_fp=float(cfg_e5["c_fp"]),
            c_fn=float(cfg_e5["c_fn"]),
            margin=float(cfg_e5["margin"]),
            reg_lambda=float(cfg_e5["reg_lambda"]),
            mining_strategy=str(cfg_e5["mining_strategy"]),
            n_triplets=int(cfg_e5["n_triplets"]),
            candidate_pool_size=int(cfg_e5["candidate_pool_size"]),
            max_iter=int(cfg_e5["max_iter"]),
            batch_size=256,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_train_raw.iloc[tr_mask].reset_index(drop=True), y_train[tr_mask])
        oof_probs[va_mask] = clf.predict_proba(X_train_raw.iloc[va_mask].reset_index(drop=True))[:, 1]
    return oof_probs


def run_calibration_study(
    oof_probs: np.ndarray,
    y_train: np.ndarray,
    test_prob_e5: np.ndarray,
    y_test: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit Platt Scaling & Isotonic Calibration strictly on 5-fold OOF probabilities."""
    # Platt scaling on OOF probabilities
    platt = LogisticRegression(C=1e6, max_iter=1000, random_state=RANDOM_STATE)
    platt.fit(oof_probs.reshape(-1, 1), y_train)
    test_prob_platt = platt.predict_proba(test_prob_e5.reshape(-1, 1))[:, 1]

    # Isotonic regression on OOF probabilities
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(oof_probs, y_train)
    test_prob_iso = iso.predict(test_prob_e5)

    cal_probs = {
        "E5_Uncalibrated": test_prob_e5,
        "E5_Platt": test_prob_platt,
        "E5_Isotonic": test_prob_iso,
    }

    rows = []
    scenarios = [
        ("1:1 (Standard)", 1.0, 0.50),
        ("3:1 (Master Doc)", 3.0, 0.25),
        ("4:1 (CV Best MCC)", 4.0, 0.20),
        ("5:1 (Primary)", 5.0, 1.0 / 6.0),
    ]
    for cname, prob_arr in cal_probs.items():
        for sc_name, c_fn_val, tau in scenarios:
            m = evaluate_prob_vector(y_test, prob_arr, threshold=tau, c_fp=1.0, c_fn=c_fn_val)
            rows.append(
                {
                    "variant": cname,
                    "cost_scenario": sc_name,
                    "threshold": round(tau, 4),
                    **{k: round(v, 4) for k, v in m.items()},
                }
            )
    return pd.DataFrame(rows), cal_probs


def run_external_comparators(
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    X_test_raw: pd.DataFrame,
    y_test: np.ndarray,
    preds_df: pd.DataFrame,
    cal_probs: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Train and evaluate Master Document Sec. 11.2 external comparators on same 80:20 split."""
    prep = BaselineEuclideanPreprocessor()
    X_tr = prep.fit_transform(X_train_raw)
    X_te = prep.transform(X_test_raw)

    # Check if xgboost is available; otherwise use HistGradientBoostingClassifier (GBDT)
    try:
        from xgboost import XGBClassifier  # type: ignore

        gbdt_name = "XGBoost"
        gbdt_clf = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    except Exception:
        gbdt_name = "HistGradientBoosting (GBDT)"
        gbdt_clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.05,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
        )

    comparators = [
        ("Logistic Regression", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ("Decision Tree", DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE)),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200, max_depth=16, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
            ),
        ),
        (
            "Linear SVM (Calibrated)",
            CalibratedClassifierCV(
                LinearSVC(C=1.0, max_iter=3000, random_state=RANDOM_STATE),
                cv=5,
                method="sigmoid",
            ),
        ),
        (gbdt_name, gbdt_clf),
    ]

    rows = []
    # Include E0, E3, E5 (uncalibrated & isotonic) from locked Stage 07 for direct apples-to-apples table
    for name, p_arr, tau, regime in [
        ("E0 Standard KNN", preds_df["prob_e0"].to_numpy(), 0.50, "Standard (tau=0.50)"),
        ("E3 Feature-Weighted KNN", preds_df["prob_e3"].to_numpy(), 0.50, "Standard (tau=0.50)"),
        ("E5 DIFW-KNN (Uncalibrated)", preds_df["prob_e5"].to_numpy(), 1.0 / 6.0, "Cost-Sensitive 5:1 (tau=0.1667)"),
        ("E5 DIFW-KNN (Isotonic Cal.)", cal_probs["E5_Isotonic"], 1.0 / 6.0, "Cost-Sensitive 5:1 (tau=0.1667)"),
    ]:
        m = evaluate_prob_vector(y_test, p_arr, threshold=tau, c_fp=1.0, c_fn=5.0)
        rows.append(
            {
                "model": name,
                "regime": regime,
                "threshold": round(tau, 4),
                "fit_sec": np.nan,
                "predict_sec": np.nan,
                "peak_mem_mb": np.nan,
                **{k: round(v, 4) for k, v in m.items()},
            }
        )

    for name, clf in comparators:
        tracemalloc.start()
        t0 = time.perf_counter()
        clf.fit(X_tr, y_train)
        fit_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        probs = clf.predict_proba(X_te)[:, 1]
        pred_sec = time.perf_counter() - t1
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak_bytes / (1024.0 * 1024.0)

        for tau, regime in [(0.50, "Standard (tau=0.50)"), (1.0 / 6.0, "Cost-Sensitive 5:1 (tau=0.1667)")]:
            m = evaluate_prob_vector(y_test, probs, threshold=tau, c_fp=1.0, c_fn=5.0)
            rows.append(
                {
                    "model": name,
                    "regime": regime,
                    "threshold": round(tau, 4),
                    "fit_sec": round(fit_sec, 3),
                    "predict_sec": round(pred_sec, 3),
                    "peak_mem_mb": round(peak_mb, 2),
                    **{k: round(v, 4) for k, v in m.items()},
                }
            )

    return pd.DataFrame(rows)


def plot_calibration_curves(y_test: np.ndarray, cal_probs: dict[str, np.ndarray], out_path: Path) -> None:
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#333333", label="Perfect Calibration")
    styles = {
        "E5_Uncalibrated": ("#C0392B", "o-"),
        "E5_Platt": ("#2980B9", "s-"),
        "E5_Isotonic": ("#1E8449", "^-"),
    }
    for name, p in cal_probs.items():
        frac_pos, mean_pred = calibration_curve(y_test, np.clip(p, 0.0, 1.0), n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_test, np.clip(p, 0.0, 1.0))
        ece = expected_calibration_error(y_test, np.clip(p, 0.0, 1.0), n_bins=10)
        col, fmt = styles[name]
        ax.plot(mean_pred, frac_pos, fmt, color=col, linewidth=2.0, label=f"{name} (Brier={brier:.4f}, ECE={ece:.4f})")

    ax.set_xlabel("Mean Predicted Probability P(yes)")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.set_title("Reliability Curve on Hold-out Test Set (N=9,043): DIFW-KNN Calibration")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_external_benchmark(bench_df: pd.DataFrame, out_path: Path) -> None:
    configure_plot_style()
    cs = bench_df[bench_df["regime"] == "Cost-Sensitive 5:1 (tau=0.1667)"].copy()
    std = bench_df[bench_df["regime"] == "Standard (tau=0.50)"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))

    # Panel 1: Accuracy (Standard tau=0.50)
    s1 = std.sort_values("accuracy", ascending=True)
    c1 = ["#C0392B" if "E3" in m else "#3498DB" for m in s1["model"]]
    axes[0].barh(s1["model"], s1["accuracy"], color=c1, edgecolor="#2C3E50", linewidth=0.6)
    axes[0].set_xlim(0.84, 0.92)
    axes[0].set_title("Accuracy at Standard tau=0.50")
    for idx, v in enumerate(s1["accuracy"]):
        axes[0].text(v + 0.001, idx, f"{v:.4f}", va="center", fontsize=8)

    # Panel 2: PR-AUC (Ranking Quality, threshold-invariant)
    s2 = cs.sort_values("pr_auc", ascending=True)
    c2 = ["#C0392B" if "DIFW-KNN" in m else "#2980B9" for m in s2["model"]]
    axes[1].barh(s2["model"], s2["pr_auc"], color=c2, edgecolor="#2C3E50", linewidth=0.6)
    axes[1].set_xlim(0.0, max(s2["pr_auc"]) * 1.18)
    axes[1].set_title("PR-AUC (Threshold-Invariant Ranking)")
    for idx, v in enumerate(s2["pr_auc"]):
        axes[1].text(v + 0.008, idx, f"{v:.4f}", va="center", fontsize=8)

    # Panel 3: Mean Cost (5:1) at tau=0.1667 (Lower is Better)
    s3 = cs.sort_values("mean_cost", ascending=False)
    c3 = ["#C0392B" if "DIFW-KNN" in m else "#16A085" for m in s3["model"]]
    axes[2].barh(s3["model"], s3["mean_cost"], color=c3, edgecolor="#2C3E50", linewidth=0.6)
    axes[2].set_xlim(0.0, max(s3["mean_cost"]) * 1.18)
    axes[2].set_title("Mean Cost 5:1 at tau=0.1667 (Lower is Better)")
    for idx, v in enumerate(s3["mean_cost"]):
        axes[2].text(v + 0.005, idx, f"{v:.4f}", va="center", fontsize=8)

    fig.suptitle("External Comparator Benchmark on Locked Hold-out Test Set (N=9,043, No 'duration')", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def run_stage_10() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train_split.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_split.csv")
    folds_df = pd.read_csv(PROCESSED_DIR / "train_cv_folds.csv")
    preds_df = pd.read_csv(FINAL_DIR / "holdout_predictions_all_models.csv")
    selected_cfg = json.loads((CV_DIR / "selected_hyperparameters.json").read_text(encoding="utf-8"))

    X_train_raw = train_df.drop(columns=["y"])
    y_train = train_df["y"].to_numpy(dtype=np.int64)
    X_test_raw = test_df.drop(columns=["y"])
    y_test = test_df["y"].to_numpy(dtype=np.int64)
    fold_ids = folds_df["fold_id"].to_numpy(dtype=np.int64)

    # 1. Leak-free 5-fold OOF probabilities for E5 + Platt & Isotonic calibration
    oof_probs = compute_oof_e5_probabilities(X_train_raw, y_train, fold_ids, selected_cfg["E5"])
    cal_df, cal_probs = run_calibration_study(
        oof_probs=oof_probs,
        y_train=y_train,
        test_prob_e5=preds_df["prob_e5"].to_numpy(dtype=np.float64),
        y_test=y_test,
    )
    cal_df.to_csv(OUTPUT_DIR / "difw_knn_calibration_sensitivity.csv", index=False)

    # 2. External comparators benchmark
    bench_df = run_external_comparators(
        X_train_raw=X_train_raw,
        y_train=y_train,
        X_test_raw=X_test_raw,
        y_test=y_test,
        preds_df=preds_df,
        cal_probs=cal_probs,
    )
    bench_df.to_csv(OUTPUT_DIR / "external_comparators_benchmark.csv", index=False)

    # 3. Figures
    plot_calibration_curves(y_test, cal_probs, FIGURES_DIR / "01_calibration_reliability_curve.png")
    plot_external_benchmark(bench_df, FIGURES_DIR / "02_external_comparators_benchmark.png")

    # 4. Write Report
    report_lines = [
        "# Laporan Tambahan: Kalibrasi Probabilitas, Sensitivitas Rasio Biaya, & Pembanding Eksternal (Master Document Sec. 9.6, 11.2, 12)",
        "",
        "Seluruh eksperimen dijalankan pada *split* `80:20` yang sama (`36.168` data latih / `9.043` Hold-out Test) tanpa fitur `duration`. Kalibrator (`Platt Scaling` dan `Isotonic Regression`) di-*fit* murni pada probabilitas *Out-Of-Fold* (5-Fold CV) data latih tanpa menyentuh Hold-out Test.",
        "",
        "## 1. Evaluasi Kalibrasi Probabilitas & Sensitivitas Rasio Biaya (`E5` DIFW-KNN)",
        "",
        df_to_markdown_table(cal_df),
        "",
        "## 2. Benchmark Pembanding Eksternal (Standard `tau=0.50` vs Cost-Sensitive `tau=0.1667`)",
        "",
        df_to_markdown_table(bench_df),
        "",
        "## 3. Artefak Grafik",
        "- `outputs/external_comparators/figures/01_calibration_reliability_curve.png`",
        "- `outputs/external_comparators/figures/02_external_comparators_benchmark.png`",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")

    return {"cal_df": cal_df, "bench_df": bench_df}


def main() -> None:
    res = run_stage_10()
    print("=== Calibration & Cost-Ratio Sensitivity (5:1 & 3:1 & 1:1) ===")
    print(res["cal_df"][["variant", "cost_scenario", "accuracy", "balanced_accuracy", "f1_yes", "mcc", "mean_cost", "brier_score", "ece_10bins"]].to_string(index=False))
    print("\n=== External Comparators Benchmark ===")
    print(res["bench_df"][["model", "regime", "accuracy", "balanced_accuracy", "f1_yes", "pr_auc", "roc_auc", "mcc", "mean_cost", "fit_sec", "peak_mem_mb"]].to_string(index=False))


if __name__ == "__main__":
    main()
