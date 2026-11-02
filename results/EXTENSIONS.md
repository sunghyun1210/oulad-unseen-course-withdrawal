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
