# Meeting with Dr. Jha — project progress brief (about 5 minutes)

Project: **Which Features Transfer? Summary, Course-Relative, and Compressed Representations for Early Withdrawal Prediction on Unseen Courses** (OULAD, 7 courses, 22 offerings, 32,593 enrollments).
Draft final report: `docs/final report.docx`. Code and results: private GitHub repository (can be shared).

---

## 0. One-sentence summary (say this first)
"I test which student features keep working when a withdrawal model is used on a course it has never seen. A tuned logistic regression transfers almost without loss, tree models lose 0.01 to 0.04 AUC, and compressing the click data with PCA or PPCA does not help."

## 1. Progress since the last discussion (1.5 min)
**How I addressed your feedback.**
- *Reproduce Lim, then build on it:* done. Mixed AUROC 0.707 against 0.716; unseen 0.673 against 0.661. I report it as a partial replication.
- *Visualization (t-SNE):* done. t-SNE of each representation coloured by course, plus per-course heatmaps, reliability curves and score distributions.
- *Dimensionality reduction (PCA, PPCA, variance levels):* done on a daily "day x activity type" click matrix (520 to 1,640 columns). PCA at 90, 95 and 99% of variance and at k = 10 to 100; PPCA fitted by EM, treating activity types a course lacks as missing, at k = 10 to 100. Result: compression is below the summary features in every seed.
- *Your novelty criterion (accuracy, computational cost, or number of features):* I measured all three. Course-relative features (B) use fewer features than the summary set (12 against 20) and raise logistic-regression AUC by 0.018 at days 28 and 56. Compression improved neither accuracy nor cost.
- *LDA:* done as a reference point (one component for a binary target), at all six cutoffs. It is the weakest representation: unseen-course AUC 0.51 to 0.57, below PCA, PPCA and the raw click matrix, and near chance from day 28; the supervised projection overfits the training labels.
- *Second dataset and cross-dataset test:* not done. Leave-one-course-out over the 7 courses is my substitute, and I state it as a limitation. Public datasets with the same structure are hard to find.
- *Metrics:* kept as discussed (ROC-AUC, PR-AUC, Brier score, calibration error, precision, recall, F1).

**What is now complete.**
- Four representations at six cutoff days (0, 7, 14, 28, 42, 56): summary features (A), course-relative features (B), daily click matrix (C), PCA and PPCA compressions (D).
- Logistic regression, LightGBM and random forest, tuned inside the training rows only.
- Mixed split (5-fold grouped by student) against leave-one-course-out with test-course students removed.
- Replication of Lim (2026) as a pipeline check: mixed AUROC 0.707 against 0.716 (within tolerance), unseen 0.673 against 0.661 (slightly outside), so I report it as partial.
- Focused analyses: dimensionality reduction (PCA, PPCA), calibration (Platt), SHAP, error analysis.
- 16 automated tests, six executed notebooks, a README with run order, and a draft of the final technical report.

## 2. New experiments and results (2 min)
Main findings (per-course mean AUC, unseen courses):
1. **The gap depends on how it is measured.** A baseline that only knows the course base rate scores pooled AUC 0.611 in the mixed split and 0.405 on unseen courses. Per course, the mixed-minus-unseen gap is about 0 for logistic regression (-0.001 to 0.009) and 0.01 to 0.04 for LightGBM and random forest from day 28.
2. **Course-relative features (B).** B improves logistic regression by +0.018 AUC at days 28 and 56, mostly in courses with a late first assessment (GGG: A 0.524, B 0.597). For tree models the benefit appears only up to day 28 and reverses at day 56.
3. **Compression does not help.** PPCA and PCA (k = 50) are below the summary features in every seed (mean difference -0.02 to -0.07), and compression takes longer than fitting on the raw matrix.
4. **Where it fails.** GGG: 74% of students who withdraw look like students who stay in the click data; calibration shifts by course (GGG predicted 11.8% against 7.9% actual).

Checks I added after the main run, because seven courses give little statistical power:
- five seeds, a larger tuning budget (LightGBM 25 and random forest 12 configurations instead of 4 and 3), a fixed-capacity sweep, past-only (time-ordered) training, one-feature-at-a-time analysis, compression repeated over seeds, and a shuffled-label negative control (AUC 0.49, chance);
- tests that count courses, not students: for logistic regression at day 28, B beats A in 15 of 22 offerings but in only 4 of 7 courses, so that effect is suggestive, not established.

## 3. Challenges and plan to finish (1 min)
**Challenges.**
- Only seven courses from one institution; course-level statistical power is low.
- Absolute AUC is modest (0.60 to 0.66).
- The benefit of B depends on the model and the cutoff.
- The replication of Lim (2026) is partial.
- Past-only training lowers AUC by 0.005 to 0.035, so the main results are slightly optimistic.

**Plan.**
- Finalize the technical report in the course format.
- Record the presentation (script is ready).
- No second dataset; stated as future work.

## 4. Questions to ask Dr. Jha
1. What format and length do you expect for the final technical report, and is a PDF or Word file preferred?
2. Does the recorded presentation have a length limit or required content?
3. Is the evidence from seven courses acceptable if I state the limit clearly, or do you want a second dataset?
4. Should I share the GitHub repository, and with which account?

## 5. Likely questions and short answers
- **Why mean of per-course AUCs?** AUC pooled over courses is inflated by differences in base rate between courses; the constant-prior baseline gets 0.611 mixed and 0.405 unseen with no student information.
- **Could there be leakage?** Features use records up to day d only (tested); test-course students are removed from training; PCA and PPCA are fitted on training rows only (tested); a shuffled-label control gives AUC 0.49.
- **Why does B reverse for tree models at day 56?** Not established. Adding single absolute-schedule features (`mean_days_early`, `n_due`) helps a tree model slightly at day 56, which fits the idea that trees use schedule information B removes; combining A and B did not fix it.
- **Is the model good enough to use?** Per-course AUC is 0.60 to 0.66, so it can help prioritise outreach, not decide about individual students; it must be calibrated per course.
- **Why was your Lim replication only partial?** Mixed matches; the unseen value and the PR-AUC finding differ, probably because of feature definitions. I did not tune anything to match.
- **Is the evaluation realistic in time?** Leave-one-course-out uses later offerings too. A past-only variant lowers AUC by 0.005 to 0.035 (partly less data), so the main numbers are mildly optimistic.
- **Class imbalance?** Handled with class weights and PR-AUC as a primary metric; I did not compare resampling methods.
- **Demographics and fairness?** Excluded from the models; a subgroup analysis is not done and would be future work.
- **Why no second dataset?** In my follow-up email after our first meeting I proposed leave-one-course-out across the 7 courses as the substitute and a second dataset as optional. I did not get a reply, so I proceeded that way, and I am asking today whether you want one added. Public datasets with the same structure (course-level clicks and assessments) are hard to find, and the features would have to be rebuilt.
- **What about LDA?** I ran it as a reference point, as I said in my email: with a binary target it gives one component, so it cannot be compared at several variance levels. It is the weakest representation (unseen AUC 0.51 to 0.57; mixed split also only 0.52 to 0.57), so it overfits the training labels rather than failing only on new courses.
