# Robustness extensions

All numbers are mean over held-out courses of per-course ROC-AUC (macro AUC). Source tables: `ext_seeds_summary.csv`,
`ext_seeds_B_minus_A.csv`, `ext_regular_summary.csv`, `ext_temporal_summary.csv`, `ext_temporal_folds.csv`.
Representations A and B only; LR, LightGBM (tuned), RF (tuned) unless noted. Five seeds = the original seed 42 plus seeds 1-4.

## 1. Seeds (5 per cell)
Across seeds the standard deviation of macro AUC is at most 0.005, so the differences below are not seed noise.
LR is deterministic for a fixed split, so its unseen-course sd is ~0.

**Mixed - unseen gap (macro AUC).**

| d | A LR | B LR | A LGBM | B LGBM | A RF | B RF |
|---|---|---|---|---|---|---|
| 0 | -0.001 | 0.000 | 0.000 | 0.015 | -0.001 | 0.006 |
| 7 | -0.001 | 0.000 | 0.003 | 0.015 | 0.000 | 0.000 |
| 14 | 0.000 | 0.003 | 0.004 | 0.018 | 0.005 | 0.006 |
| 28 | 0.001 | 0.002 | 0.022 | 0.018 | 0.017 | 0.012 |
| 42 | 0.004 | 0.002 | 0.020 | 0.023 | 0.021 | 0.017 |
| 56 | 0.009 | 0.002 | 0.021 | 0.038 | 0.014 | 0.025 |

LR transfers to unseen courses with essentially no loss at every cutoff. The tree models lose 0.01-0.04 AUC from d = 28 on.

**B - A on unseen courses.** LR: B better at every cutoff (+0.001 at d = 14 to +0.018 at d = 28 and 56). LightGBM and RF:
B better for d <= 28 (LGBM d = 14 is the exception, -0.004), but A is better at d = 56
(LGBM -0.016, RF -0.014, A wins in 5 of 5 seeds). The course-relative benefit is therefore model dependent and
reverses for trees at the longest horizon.

**New cutoffs.** d = 7 and 42 follow the same pattern. At d = 7 the single feature "log total clicks" (LR, 0.605) is
already close to A (0.621); registration-only is 0.562.

## 2. Capacity sweep (fixed, untuned; seed 42; mixed - unseen gap)
| d | rep | LGBM small / mid / big | RF shallow / deep |
|---|---|---|---|
| 28 | A | 0.019 / 0.023 / 0.022 | 0.002 / 0.025 |
| 28 | B | 0.005 / 0.016 / 0.014 | 0.003 / 0.019 |
| 56 | A | 0.009 / 0.021 / 0.032 | 0.000 / 0.023 |
| 56 | B | 0.018 / 0.038 / 0.033 | 0.011 / 0.045 |

The smallest/shallowest setting has a smaller gap than the largest/deepest one in all 8 comparisons, but the order is not
monotone in every case (e.g. LightGBM mid > big at d = 56 B, small ~ big at d = 28 A).
This supports, but does not prove, the explanation that flexible models fit course-specific structure.
It is one seed and untuned, so treat it as descriptive.

## 3. Past-only (time-ordered) training
For each held-out (course, presentation), train only on other courses' strictly earlier presentations (test-course
students removed) and compare with leave-one-course-out on the identical test rows (19 folds per cutoff; no past
data exists for 2013B).

| d | LR A | LR B | LGBM A | LGBM B |
|---|---|---|---|---|
| 14 | -0.008 | -0.008 | -0.011 | -0.011 |
| 28 | -0.013 | -0.005 | -0.035 | -0.028 |
| 56 | -0.013 | -0.010 | -0.024 | -0.019 |

(Entries are past-only minus leave-one-course-out AUC.) Past-only is lower in 13-17 of 19 folds, so the main results are
mildly optimistic, by about 0.005-0.035 AUC. Caveat: the past-only training sets are also smaller, so part of the drop is
less data rather than time order.

## 4. Compression at the new cutoffs (full pipeline, seed 42)
Unseen-course macro AUC, LR / LightGBM: d = 7: A 0.621 / 0.602, PCA k=50 0.587 / 0.586, PPCA k=50 0.586 / 0.588, C 0.579 / 0.589.
d = 42: A 0.627 / 0.625, PCA 0.575 / 0.572, PPCA 0.568 / 0.558, C 0.551 / 0.576. Compression stays below A.

## 5. Negative control
Training labels shuffled (3 shuffles per course), LR, d = 28, unseen: mean AUC 0.494 (A) and 0.493 (B); per-course means 0.45-0.58.
Individual courses can deviate from 0.5 because a random weight vector can align with real feature-label structure; the mean is at chance.
See `sanity_shuffled_labels.csv`; figure `figures/fig8_seed_robustness.png` plots the seed results.

## 6. Larger tuning budget (LightGBM 25, RF 12 configurations; seed 42)
Unseen macro AUC changes by at most 0.009 (largest: LightGBM A at d = 14, +0.009). Gaps are unchanged and the d = 56 reversal remains
(B - A: LightGBM -0.017, RF -0.014, LR +0.018). LR is still the best model for B at every cutoff (d = 56: LR 0.655, RF 0.636, LightGBM 0.627).
Table: `ext_tuned_summary.csv`.

## 7. A+B and single-feature analysis (unseen, effects relative to B)
A+B does not beat the better of A and B (LR: B 0.632 vs A+B 0.630 at d = 28; 0.655 vs 0.644 at d = 56).
Most useful B features for LR: `no_assessment_due` (-0.013/-0.014 when dropped), `late_share` (-0.011/-0.006), `studied_credits` (-0.009/-0.005).
At d = 56 adding `mean_days_early` (+0.007) or `n_due` (+0.006) from A helps the fixed LightGBM slightly. Table: `ext_ablate_summary.csv`.

## 8. Counting courses, not students (`course_level_tests.csv`, `offering_auc.csv`)
LR, B - A at d = 28: B better in 15/22 offerings (Wilcoxon p = 0.028) but 4/7 courses; course-bootstrap interval -0.002 to 0.033; sign-flip p = 0.31.
LightGBM, A, mixed - unseen gap at d = 56: positive in 7/7 courses (mean 0.021, interval 0.010-0.034, sign-flip p = 0.016).
Averaging per-fold AUCs instead of pooling the five mixed folds changes macro AUC by at most 0.003 (`mixed_fold_vs_pooled.csv`).

## 9. Compression across seeds (`ext_compress_summary.csv`)
C, PCA (k=50) and PPCA (k=50) with seeds 1-3 plus seed 42, d = 14, 28, 56, LR and LightGBM. All stay below A in every seed.
Mean difference to A (unseen): PPCA -0.031 to -0.068, PCA -0.023 to -0.067, C -0.014 to -0.079. The least negative PPCA - A in any seed is -0.024 (LightGBM, d = 14).

## 10. LDA reference (`ext_lda_summary.csv`, `ext_lda.txt`)
One-component LDA on the click matrix (fitted on training rows and labels only; missing cells zero), with and without shrinkage, all six cutoffs, mixed and unseen, LR and LightGBM, seed 42.
Unseen macro AUC 0.51-0.57, below PCA, PPCA and the raw matrix at every cutoff and close to chance from day 28. Mixed-split AUC is also only 0.52-0.57 (overfitting). Fit time 23-300 s summed over folds.

## 11. Precision, recall, F1 and precision-recall curves (`metrics_prf_macro.csv`, `metrics_prf_per_course.csv`, `fig9_pr_curves.png`)
Requested after the mid-project meeting. Threshold = the maximum-F1 point of the calibrated out-of-fold scores on the TRAINING rows (never the test course). Per-course values, then averaged over courses.
Unseen courses, day 28 / day 56: F1 is 0.26-0.31 and 0.27-0.31. Flagging every student gives F1 = 2p/(1+p) = 0.288 / 0.247, so F1 at the chosen threshold is about the same as the trivial rule: F1 alone says little here, which is why AUC and PR-AUC are the main metrics.
At equal workload (flag the 20% highest-risk students in each course), precision is 0.26-0.28 against a prevalence of 0.172 (day 28) and 0.24-0.25 against 0.144 (day 56), i.e. 1.4-1.7 times chance; recall 0.31-0.33 (day 28) and 0.33-0.36 (day 56). Logistic regression on B is slightly best (day 28: precision 0.279, recall 0.325; A: 0.271, 0.309).
PR curves (fig9, day 28): B above A above the no-skill line; the click matrix C and PPCA k=50 are at the no-skill line (AP 0.160 and 0.171 against prevalence 0.183): the raw clicks carry almost no usable signal on unseen courses. By course (right panel) GGG is at or below its prevalence; CCC and DDD are best.

## 12. Why PCA / PPCA / LDA underperform (`pca_diagnosis.csv`, `pca_components.csv`, `fig10_pca_diagnosis.png`)
Logistic regression, unseen courses, macro AUC, day 28 / day 56.
- H1 "compression loses the information in the click matrix": not supported. The raw matrix C (1,080 / 1,640 columns) scores 0.553 / 0.558, PCA k=50 0.561 / 0.592: compression does not make it worse.
- H2 "compression is harmful in itself / too few features": not supported. PCA applied to the dense summary set A (20 -> 10 components) scores 0.614 / 0.636 against 0.614 / 0.637 for A itself.
- H3 "variance is not relevance": supported. PC1 (17% of variance, overall activity level) is the only component with signal (held-out |AUC - 0.5| about 0.09); PC2 (3% of variance) is mostly the course (28% of its variance is course identity) and carries no signal. Adding components lowers AUC (day 28: k=1 0.590, k=10 0.572, k=50 0.561, k=200 0.555): the extra components add course-specific noise.
- H4 "supervised column choice beats variance-ordered components": partly. The 50 columns with the best training AUC score 0.574 / 0.611 against 0.561 / 0.592 for PCA k=50, but still below A (0.614 / 0.637).
Conclusion: the weakness is the input (a click matrix with little course-independent signal), not the compression. The explanation "too few features" is not what the data show: more components make it worse, and compressing a dense feature set loses nothing.

## 13. Explainability (`explain_shap_rank_stability.csv`, `explain_lr_coefs.csv`, `fig11_explain.png`)
- SHAP of LightGBM (A, B; held-out GGG, CCC, EEE): the rank order of feature importance in the training courses and in the held-out course agrees (Spearman 0.64-0.85), but the top feature changes in 3 of 6 cases. For A the schedule feature `n_due` is much more important in the held-out course (mean |SHAP| 0.21) than in the training courses (0.08): the tree uses schedule information that differs between courses. For B the same features (`rel_nsub_pct`, `studied_credits`, `late_share` or `rel_recent_clicks_pct`) stay in the top 3 in all three courses.
- Logistic regression coefficients (standardised, one fit per held-out course, day 28): the sign is identical in all seven fits for 92% of the B features (70% of A) and the spread is small. Stable weights are a direct reason why the linear model transfers.

## 14. Why the three models differ (summary of sections 2, 6, 7, 12, 13)
1. The mixed - unseen gap grows with model capacity: at day 28 / 56 (A) shallow random forest 0.002 / 0.000, small LightGBM 0.019 / 0.009, deep random forest 0.025 / 0.023, big LightGBM 0.022 / 0.032 (`ext_regular_summary.csv`). A shallow model transfers like logistic regression.
2. Flexible models rely on course-specific information (SHAP, section 13), mainly schedule features; logistic regression keeps the same weights in every course.
3. B removes much of the absolute schedule information, which helps the linear model; trees at day 56 lose from it (adding `mean_days_early` or `n_due` back helps a fixed tree, section 7).
4. A larger tuning budget changes AUC by at most 0.009 (section 6), so the gap is not an artefact of too little tuning.

## 15. Tuning the tree models differently (`ext_reg_tuning_summary.csv`, `s22_reg_tuning.py`)
Strongly regularised search space (LightGBM 3-8 leaves, min child 100-600, L2 1-100; random forest depth 3-6, leaf 50-400; finer C grid for LR), same protocol, seed 42.
- Unseen macro AUC, A: day 28 LR 0.614, RF 0.623 (was 0.616), LightGBM 0.611; day 56 LR 0.637, RF 0.651, LightGBM 0.648 (was 0.637). Regularised trees match or beat LR on A (+0.009 at day 28, +0.011 to +0.014 at day 56).
- Unseen macro AUC, B: day 28 LR 0.631, LightGBM 0.629, RF 0.626; day 56 LR 0.654, LightGBM 0.640, RF 0.637. On B, LR stays best or tied.
- Gap: regularisation narrows the tree gap (LightGBM, B, day 28 0.016 -> 0.011; day 56 0.038 -> 0.031; RF, A, day 28 0.015 -> 0.010) but not to the LR level (0.000-0.003).
- Best unseen AUC overall: logistic regression on B (0.631 at day 28, 0.654 at day 56). Single seed; differences below about 0.005 are within seed noise (section 1).
