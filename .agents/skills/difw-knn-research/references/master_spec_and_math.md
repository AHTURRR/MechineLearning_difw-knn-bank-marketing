# DIFW-KNN Mathematical Specification, Module Contracts & Evaluation Design

## 1. Three-Layer Architecture & Formulations

Let $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$ with $y_i \in \{0, 1\}$ (`1 = yes`, `0 = no`) and $p$ features after domain preprocessing.

### Layer 1: Mixed-Type Dissimilarity
- **Numeric feature $j$:**
  $$d_j(x, z) = \min\left(1, \frac{|x_j - z_j|}{\max(Q_{95,j} - Q_{05,j}, \epsilon_s)}\right)$$
  where $Q_{95,j}, Q_{05,j}$ are computed strictly on the training fold.
- **Categorical / binary feature $j$:**
  $$d_j(x, z) = \begin{cases} 0, & x_j = z_j \\ 1, & x_j \neq z_j \end{cases}$$
- **Weighted aggregate:**
  $$D_w(x, z) = \sum_{j=1}^p w_j d_j(x, z), \quad w_j \ge 0,\; \sum_{j=1}^p w_j = 1$$
  *Caveat:* Clipped weighted dissimilarity lies in $[0, 1]$ and is used operationally; do not claim it strictly satisfies the triangle inequality.

### Layer 2: Class-Balanced Triplet Margin Loss & Weight Learning
- **Triplets $(a, p, n)$:** $y_a = y_p$ and $y_a \neq y_n$, sampled class-balanced from the training fold only.
- **Objective (convex in $w$ for fixed per-feature dissimilarities):**
  $$\mathcal{L}(w) = \frac{1}{T}\sum_{t=1}^{T} \max\left(0,\; m + D_w(a_t, p_t) - D_w(a_t, n_t)\right) + \lambda \|w - u\|_2^2$$
  where $u = (1/p, \dots, 1/p)$ and $w^* = \arg\min_{w \in \Delta} \mathcal{L}(w)$ on simplex $\Delta = \{w : w_j \ge 0, \sum_j w_j = 1\}$.

### Layer 3: Distance-Weighted KNN, Local Probability & Cost-Sensitive Decision
- **Neighbor weight:** $\alpha_i(x) = (D_{w^*}(x, x_i) + \epsilon)^{-q}$ for $i \in N_k(x)$ (handle zero-distance explicitly and consistently).
- **Local class score:**
  $$\hat{P}(y=1 \mid x) = \frac{\sum_{i \in N_k(x)} \alpha_i(x)\,\mathbb{I}(y_i = 1)}{\sum_{i \in N_k(x)} \alpha_i(x)}$$
  *Caveat:* Treat as a local weighted score; check calibration on validation data before interpreting as calibrated expected risk.
- **Cost-Sensitive Decision Rule:** Predict `yes` iff $\hat{P}(y=1 \mid x) \ge \tau$, where $\tau = \frac{C_{FP}}{C_{FP} + C_{FN}}$. Report cost-ratio sensitivity (e.g., `1:3`, `1:5`, etc.).

## 2. Research Questions & Hypotheses (Master Document)

- **RM1:** Does Mixed-Type Distance provide a better proximity representation than Euclidean Distance on mixed data?
- **RM2:** Are feature weights learned via Balanced Triplet Margin Loss more effective than uniform weights?
- **RM3:** How does the Cost-Sensitive Decision Rule change Precision, Recall, and expected cost on class `yes`?
- **RM4:** Does integrating all DIFW-KNN components yield measurable gains over baselines under the same protocol?
- **RM5:** How stable are feature weights and performance across seeds, parameters, and cost scenarios?

- **H1:** `E2` (Mixed-Type KNN) improves over `E0` (Standard KNN).
- **H2:** `E3` (Feature-Weighted KNN) improves over `E2`.
- **H3:** `E4` (Cost-Sensitive KNN) improves Recall–Precision trade-off and/or expected cost vs `E2`.
- **H4:** `E5` (Full DIFW-KNN) yields measurable overall gains over `E0`–`E4` considering variance and runtime.

## 3. Ablation Suite (`E0`–`E5`) & External Comparators

| ID | Model | Components | Purpose |
| :--- | :--- | :--- | :--- |
| `E0` | Standard KNN | One-hot + scaling + Euclidean + uniform voting | Base reference |
| `E1` | Optimized KNN | Tuned $k$ and neighbor weighting | Baseline optimization |
| `E2` | Mixed-Type KNN | Mixed dissimilarity + uniform weights | Distance effect |
| `E3` | Feature-Weighted KNN | Mixed dissimilarity + triplet learned weights | Weighting effect |
| `E4` | Cost-Sensitive KNN | Mixed dissimilarity + uniform weights + cost rule | Decision rule effect |
| `E5` | Full DIFW-KNN | Mixed + learned weights + local prob + cost rule | Full integration |

**External Comparators (Master Document Sec. 11.2):** `Logistic Regression`, `Decision Tree`, `Random Forest`, `SVM`, `XGBoost` on the exact same split and leak-free preprocessing. Optional literature adaptations: *Improved KNN (2021)*, *SVM-KNN (2022)*, *Feature Selection + KNN (2025)*, *KNN + CTGAN (2026)* (label as *"adaptasi implementasi berdasarkan deskripsi artikel"*).

## 4. Mandatory Component Verification Criteria

- **Mixed-Type Distance (`tests/test_mixed_distance.py`):** $D(x,x)=0$, symmetry, same category = `0`, different = `1`, numeric in `[0,1]`, weighted aggregate in `[0,1]`, uniform weights = mean, constant features safe (no div-by-zero), missing/`unknown` handled cleanly, no test stats used.
- **Triplet Learning (`tests/test_triplet_learning.py`):** Valid anchor-positive/negative labels, non-negative loss, zero loss when margin satisfied, positive loss when violated, finite-difference gradient check, simplex constraints ($w_j \ge 0, \sum w_j = 1$), objective non-increasing on training data, multi-seed stability.
- **Classifier & Decision (`tests/test_difw_knn.py`):** Clean `fit/predict/predict_proba`, zero-distance handling, configurable threshold/cost, no test-label leakage.
