# Laporan Tambahan: Kalibrasi Probabilitas, Sensitivitas Rasio Biaya, & Pembanding Eksternal (Master Document Sec. 9.6, 11.2, 12)

Seluruh eksperimen dijalankan pada *split* `80:20` yang sama (`36.168` data latih / `9.043` Hold-out Test) tanpa fitur `duration`. Kalibrator (`Platt Scaling` dan `Isotonic Regression`) di-*fit* murni pada probabilitas *Out-Of-Fold* (5-Fold CV) data latih tanpa menyentuh Hold-out Test.

## 1. Evaluasi Kalibrasi Probabilitas & Sensitivitas Rasio Biaya (`E5` DIFW-KNN)

| variant | cost_scenario | threshold | accuracy | balanced_accuracy | precision_yes | recall_yes | f1_yes | pr_auc | roc_auc | mcc | g_mean | mean_cost | brier_score | ece_10bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E5_Uncalibrated | 1:1 (Standard) | 0.5 | 0.8968 | 0.6075 | 0.6731 | 0.2297 | 0.3425 | 0.4479 | 0.7888 | 0.3528 | 0.4757 | 0.1032 | 0.082 | 0.0125 |
| E5_Uncalibrated | 3:1 (Master Doc) | 0.25 | 0.8775 | 0.7039 | 0.4764 | 0.4773 | 0.4769 | 0.4479 | 0.7888 | 0.4075 | 0.6664 | 0.2448 | 0.082 | 0.0125 |
| E5_Uncalibrated | 4:1 (CV Best MCC) | 0.2 | 0.8722 | 0.7132 | 0.458 | 0.5057 | 0.4807 | 0.4479 | 0.7888 | 0.4086 | 0.6823 | 0.3013 | 0.082 | 0.0125 |
| E5_Uncalibrated | 5:1 (Primary) | 0.1667 | 0.8628 | 0.7185 | 0.4299 | 0.5302 | 0.4748 | 0.4479 | 0.7888 | 0.3998 | 0.6934 | 0.3571 | 0.082 | 0.0125 |
| E5_Platt | 1:1 (Standard) | 0.5 | 0.8951 | 0.6159 | 0.6288 | 0.2514 | 0.3592 | 0.4479 | 0.7888 | 0.3528 | 0.4965 | 0.1049 | 0.0824 | 0.0165 |
| E5_Platt | 3:1 (Master Doc) | 0.25 | 0.8817 | 0.6895 | 0.4936 | 0.4386 | 0.4645 | 0.4479 | 0.7888 | 0.3991 | 0.6422 | 0.2497 | 0.0824 | 0.0165 |
| E5_Platt | 4:1 (CV Best MCC) | 0.2 | 0.8776 | 0.7027 | 0.4767 | 0.4745 | 0.4756 | 0.4479 | 0.7888 | 0.4063 | 0.6646 | 0.3069 | 0.0824 | 0.0165 |
| E5_Platt | 5:1 (Primary) | 0.1667 | 0.8747 | 0.7097 | 0.4665 | 0.4943 | 0.48 | 0.4479 | 0.7888 | 0.4091 | 0.6762 | 0.3619 | 0.0824 | 0.0165 |
| E5_Isotonic | 1:1 (Standard) | 0.5 | 0.8964 | 0.592 | 0.7079 | 0.1947 | 0.3054 | 0.4353 | 0.7885 | 0.3352 | 0.4389 | 0.1036 | 0.0818 | 0.0045 |
| E5_Isotonic | 3:1 (Master Doc) | 0.25 | 0.8696 | 0.7159 | 0.45 | 0.5151 | 0.4804 | 0.4353 | 0.7885 | 0.4074 | 0.6871 | 0.2438 | 0.0818 | 0.0045 |
| E5_Isotonic | 4:1 (CV Best MCC) | 0.2 | 0.8583 | 0.7218 | 0.4188 | 0.5435 | 0.4731 | 0.4353 | 0.7885 | 0.3973 | 0.6994 | 0.3019 | 0.0818 | 0.0045 |
| E5_Isotonic | 5:1 (Primary) | 0.1667 | 0.8546 | 0.7242 | 0.4101 | 0.5539 | 0.4713 | 0.4353 | 0.7885 | 0.395 | 0.7038 | 0.3542 | 0.0818 | 0.0045 |

## 2. Benchmark Pembanding Eksternal (Standard `tau=0.50` vs Cost-Sensitive `tau=0.1667`)

| model | regime | threshold | fit_sec | predict_sec | peak_mem_mb | accuracy | balanced_accuracy | precision_yes | recall_yes | f1_yes | pr_auc | roc_auc | mcc | g_mean | mean_cost | brier_score | ece_10bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 Standard KNN | Standard (tau=0.50) | 0.5 | nan | nan | nan | 0.8884 | 0.5904 | 0.565 | 0.2013 | 0.2969 | 0.2921 | 0.7014 | 0.2907 | 0.4441 | 0.4853 | 0.0963 | 0.0714 |
| E3 Feature-Weighted KNN | Standard (tau=0.50) | 0.5 | nan | nan | nan | 0.8968 | 0.6075 | 0.6731 | 0.2297 | 0.3425 | 0.4479 | 0.7888 | 0.3528 | 0.4757 | 0.4637 | 0.082 | 0.0125 |
| E5 DIFW-KNN (Uncalibrated) | Cost-Sensitive 5:1 (tau=0.1667) | 0.1667 | nan | nan | nan | 0.8628 | 0.7185 | 0.4299 | 0.5302 | 0.4748 | 0.4479 | 0.7888 | 0.3998 | 0.6934 | 0.3571 | 0.082 | 0.0125 |
| E5 DIFW-KNN (Isotonic Cal.) | Cost-Sensitive 5:1 (tau=0.1667) | 0.1667 | nan | nan | nan | 0.8546 | 0.7242 | 0.4101 | 0.5539 | 0.4713 | 0.4353 | 0.7885 | 0.395 | 0.7038 | 0.3542 | 0.0818 | 0.0045 |
| Logistic Regression | Standard (tau=0.50) | 0.5 | 0.204 | 0.003 | 1.18 | 0.893 | 0.5831 | 0.6562 | 0.1786 | 0.2808 | 0.4113 | 0.772 | 0.3043 | 0.42 | 0.4914 | 0.0851 | 0.0123 |
| Logistic Regression | Cost-Sensitive 5:1 (tau=0.1667) | 0.1667 | 0.204 | 0.003 | 1.18 | 0.8534 | 0.6968 | 0.3977 | 0.4924 | 0.44 | 0.4113 | 0.772 | 0.3595 | 0.6662 | 0.3842 | 0.0851 | 0.0123 |
| Decision Tree | Standard (tau=0.50) | 0.5 | 0.285 | 0.004 | 9.15 | 0.8925 | 0.5956 | 0.6215 | 0.2079 | 0.3116 | 0.3511 | 0.7343 | 0.3168 | 0.4522 | 0.4782 | 0.0874 | 0.0076 |
| Decision Tree | Cost-Sensitive 5:1 (tau=0.1667) | 0.1667 | 0.285 | 0.004 | 9.15 | 0.8382 | 0.6759 | 0.354 | 0.4641 | 0.4016 | 0.3511 | 0.7343 | 0.3139 | 0.6419 | 0.4126 | 0.0874 | 0.0076 |
| Random Forest | Standard (tau=0.50) | 0.5 | 4.435 | 0.175 | 34.13 | 0.8947 | 0.5829 | 0.6992 | 0.1758 | 0.281 | 0.4549 | 0.8049 | 0.3154 | 0.4172 | 0.491 | 0.0814 | 0.0148 |
| Random Forest | Cost-Sensitive 5:1 (tau=0.1667) | 0.1667 | 4.435 | 0.175 | 34.13 | 0.8552 | 0.7331 | 0.4143 | 0.5737 | 0.4812 | 0.4549 | 0.8049 | 0.4067 | 0.7156 | 0.3442 | 0.0814 | 0.0148 |
| Linear SVM (Calibrated) | Standard (tau=0.50) | 0.5 | 0.985 | 0.024 | 16.49 | 0.8935 | 0.5941 | 0.6418 | 0.2032 | 0.3087 | 0.4116 | 0.7688 | 0.3202 | 0.4474 | 0.4794 | 0.0864 | 0.0235 |
| Linear SVM (Calibrated) | Cost-Sensitive 5:1 (tau=0.1667) | 0.1667 | 0.985 | 0.024 | 16.49 | 0.883 | 0.6738 | 0.5 | 0.4008 | 0.4449 | 0.4116 | 0.7688 | 0.3833 | 0.616 | 0.3974 | 0.0864 | 0.0235 |
| HistGradientBoosting (GBDT) | Standard (tau=0.50) | 0.5 | 4.208 | 0.074 | 23.95 | 0.8967 | 0.6152 | 0.655 | 0.2476 | 0.3594 | 0.4737 | 0.8071 | 0.3601 | 0.4933 | 0.4554 | 0.0802 | 0.0139 |
| HistGradientBoosting (GBDT) | Cost-Sensitive 5:1 (tau=0.1667) | 0.1667 | 4.208 | 0.074 | 23.95 | 0.8642 | 0.7366 | 0.4382 | 0.5699 | 0.4955 | 0.4737 | 0.8071 | 0.4234 | 0.7175 | 0.3371 | 0.0802 | 0.0139 |

## 3. Artefak Grafik
- `outputs/external_comparators/figures/01_calibration_reliability_curve.png`
- `outputs/external_comparators/figures/02_external_comparators_benchmark.png`
