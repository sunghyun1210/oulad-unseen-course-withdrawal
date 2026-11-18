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
