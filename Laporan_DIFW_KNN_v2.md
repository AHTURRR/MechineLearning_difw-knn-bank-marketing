# LAPORAN EKSPERIMEN PENGEMBANGAN `DIFW-KNN v2`

**Modul:** `src/difw_knn_v2.py` | **Skrip:** `src/12_difw_knn_v2_experiment.py`  
**Protokol:** 100% bebas kebocoran data (*leak-free*) pada split terkunci `80:20` (`36.168` 5-Fold CV vs `9.043` Hold-out Test, tanpa `duration`).

## 1. Peningkatan Arsitektur `DIFW-KNN v2` dibanding `v1`
1. **Signed-Log Transform** (`sign(x) * log1p(|x|)`) pada fitur numerik sangat menceng (`balance`, `campaign`, `previous`) sebelum normalisasi interkuantil `Q95 - Q05`.
2. **Hybrid Value Difference Metric (HVDM)** untuk fitur kategorikal dengan *m-estimate smoothing* ($m_0 = 20$) yang dihitung eksklusif pada fold latih.
3. **2-Round Iterative Local-Context Triplet Weight Learning** (penambangan triplet tahap 2 di ruang bobot hasil tahap 1).
4. **Adaptive Local-Bandwidth Exponential Kernel** ($\alpha_i = \exp(-\beta d_i / d_k)$).

## 2. Konfigurasi Pemenang dari 5-Fold CV
- **Variant:** `v2_F_hvdm050_iter2` (`alpha_vdm=0.5`, `use_signed_log=True`, `n_rounds=2`)
- **k:** `91` | **Kernel:** `adaptive_exp` (`param=1.5`)
- **CV OOF PR-AUC:** `0.4197` | **CV OOF ROC-AUC:** `0.7746`

## 3. Perbandingan Final pada Hold-out Test Set (`9.043` Baris)

| Model | Threshold | Accuracy (95% CI) | Recall (`yes`) | F1 (`yes`) | PR-AUC | ROC-AUC | MCC | Cost Red. vs E0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DIFW-KNN v2 (Standard tau=0.50)** | `0.5000` | **`0.8951`** `[0.8889, 0.9008]` | `0.2202` | `0.3293` | **`0.4344`** | **`0.7911`** | `0.3379` | `3.19%` |
| **DIFW-KNN v2 (CV MaxAcc tau=0.520)** | `0.5200` | **`0.8955`** `[0.8893, 0.9014]` | `0.2089` | `0.3187` | `0.4344` | `0.7911` | `0.3354` | `2.19%` |
| **DIFW-KNN v2 (Cost-Sensitive 5:1)** | `0.1667` | `0.8624` `[0.8557, 0.8690]` | **`0.5388`** | **`0.4782`** | **`0.4344`** | **`0.7911`** | **`0.4035`** | **`27.18%`** |
| `E3` DIFW-KNN v1 (Standard) | `0.5000` | `0.8968` `[0.8907, 0.9027]` | `0.2297` | `0.3425` | `0.4479` | `0.7888` | `0.3528` | `4.47%` |
| `E5` DIFW-KNN v1 (Cost 5:1) | `0.1667` | `0.8628` `[0.8558, 0.8694]` | `0.5302` | `0.4748` | `0.4479` | `0.7888` | `0.3998` | `26.43%` |
| `HistGradientBoosting (GBDT)` (Std) | `0.5000` | `0.8967` | `0.2476` | `0.3594` | `0.4737` | `0.8071` | `0.3601` | `6.17%` |
| `HistGradientBoosting (GBDT)` (5:1) | `0.1667` | `0.8642` | `0.5699` | `0.4955` | `0.4737` | `0.8071` | `0.4234` | `30.54%` |

Total waktu eksekusi: `536.4` detik.