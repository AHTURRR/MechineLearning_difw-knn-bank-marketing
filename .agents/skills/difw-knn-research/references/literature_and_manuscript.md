# DIFW-KNN Literature Matrix, Closest Studies, Manuscript Structure & Risks

## 1. Four Closest Prior Studies (Audit Full-Text & Scopus Before Final Citation)

1. **Koumétio & Toulni (2021)** — *Improving KNN Model for Direct Marketing Prediction in Smart Cities* (`https://doi.org/10.1007/978-3-030-72065-0_7`).
   - Focus: Improved/speeded KNN with type-aware preprocessing, imputation, normalization, feature filtering, similarity, and $K$ tuning.
   - *Differentiator:* DIFW-KNN learns continuous supervised feature weights via triplet loss rather than binary feature filtering.
2. **Yu & Huo (2022)** — *Classification of Imbalanced Data Set in Financial Field Based on Combined Algorithm* (`https://doi.org/10.1155/2022/1839204`).
   - Focus: Two-stage One-Class SVM + KNN on boundary/outlier samples (includes Bank Marketing 45,211; 10-fold CV; G-Mean, AUC, F1).
   - *Differentiator:* DIFW-KNN is a unified single-pipeline KNN with learned mixed-type geometry + local cost-sensitive decision.
3. **Faizan & Mohammad (2025)** — *Metaheuristic Algorithms for Feature Selection (2014–2024)* (`https://doi.org/10.4018/IJAMC.397402`).
   - Focus: ZOA/ACO/GWO metaheuristic feature subset selection + KNN ($k=5$) on Bank Marketing 45,211.
   - *Differentiator:* Continuous simplex feature weights directly inside mixed-type dissimilarity rather than hard subset selection.
4. **Yusof & Fajila (2026)** — *Conditional Tabular GAN-Based Synthetic Data Generation for Model Generalisation Improvement* (`https://doi.org/10.32890/jict2026.25.1.1`).
   - Focus: CTGAN synthetic tabular data augmentation with KNN/RF/SVM/GBM.
   - *Differentiator:* DIFW-KNN operates at the algorithm level (distance geometry + weights + decision rule) without synthetic data generation.

## 2. Full 15-Paper Initial Reference List (Verify DOI, Full-Text & Scopus Status)

1. UCI Bank Marketing (`https://archive.ics.uci.edu/dataset/222/bank+marketing`, DOI `https://doi.org/10.24432/C5K306`)
2. Moro, Rita, & Cortez (2014), *DSS* (`https://doi.org/10.1016/j.dss.2014.03.001`)
3. Marinakos & Daskalaki (2017) (`https://doi.org/10.1057/s41270-017-0013-7`)
4. Ghatasheh et al. (2020) (`https://doi.org/10.3390/app10072581`)
5. Yan et al. (2020) (`https://doi.org/10.1016/j.asoc.2020.106259`)
6. Koumétio & Toulni (2021) (`https://doi.org/10.1007/978-3-030-72065-0_7`)
7. Feng et al. (2022) (`https://doi.org/10.1016/j.jbusres.2021.09.067`)
8. Tékouabou et al. (2022) (`https://doi.org/10.3390/jrfm15060269`)
9. Yu & Huo (2022) (`https://doi.org/10.1155/2022/1839204`)
10. Hayder et al. (2023) (`https://doi.org/10.11591/ijece.v13i1.pp1086-1096`)
11. Guo et al. (2023) (`https://doi.org/10.1038/s41598-023-47177-7`)
12. Nasir et al. (2024) (`https://doi.org/10.32604/cmc.2024.055192`)
13. Botlhoko & Montshiwa (2025/2026) (`https://doi.org/10.12688/f1000research.168092.3`)
14. Faizan & Mohammad (2025) (`https://doi.org/10.4018/IJAMC.397402`)
15. Dong et al. (2026) (`https://doi.org/10.3390/e28030354`)
16. Nasir et al. (2026) (`https://doi.org/10.1371/journal.pone.0348767`)
17. Yusof & Fajila (2026) (`https://doi.org/10.32890/jict2026.25.1.1`)

## 3. Target Manuscript Structure (`Manuscript_DIFW_KNN.docx` / `.md`)

1. **Title, Abstract & Keywords** (context, problem, method, dataset, protocol, verified results, conclusion).
2. **Introduction** (bank telemarketing context, mixed data, imbalance, KNN limits, research gap, objectives, contributions).
3. **Related Work** (Bank Marketing, KNN for direct marketing, mixed-type distance, feature weighting, triplet learning, cost-sensitive, XAI).
4. **Proposed Method (DIFW-KNN)** (domain features, mixed dissimilarity, balanced triplet sampling, triplet margin loss, simplex optimization, weighted KNN, local probability, cost-sensitive decision, pseudocode & complexity).
5. **Experimental Setup** (dataset, preprocessing, split, baselines + external comparators, CV tuning, metrics, ablation `E0`–`E5`, software/hardware, seeds).
6. **Results and Discussion** (dataset profile, baseline & comparator results, DIFW-KNN performance, ablation, feature weights, cost trade-off, LIME, runtime/memory, limitations).
7. **Conclusion & Future Work** (answers to RM1–RM5 / H1–H4, verified contributions, limitations, future work).
8. **References** (all DOIs and full-text audited).

## 4. Threats to Validity & Limitations to Explicitly Address

1. Cross-paper scores cannot be ranked directly due to protocol differences.
2. Individual components exist separately; novelty lies in the integrated pipeline and controlled ablation.
3. Clipped weighted dissimilarity may not satisfy the triangle inequality.
4. KNN local weighted score is not automatically calibrated probability.
5. Triplet overfitting risk if triplets are excessive/repetitive.
6. Computational/memory cost of $k$-NN search on `45,211` rows.
7. Single historical dataset limits external validity across banks/countries/periods.
8. Feature weights and LIME do not establish causality.
9. Experimental cost ratios are simulations, not actual bank financial figures.
10. Real-world deployment requires fairness, privacy, and consent review.
