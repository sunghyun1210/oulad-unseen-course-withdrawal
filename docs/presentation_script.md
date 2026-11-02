# Presentation script (about 7 minutes, 8 slides)

Title: **Which Features Transfer? Early Withdrawal Prediction on Unseen Courses** — SungHyun Lee, CSC 586

Numbers below come from `results/` (macro AUC = mean of per-course AUCs; seed 42 unless stated). Check them against the final report before recording.

---

## Slide 1 — Problem (45 s)
**On the slide:** early-warning model trained on past courses, used on a course it has never seen. OULAD: 7 courses, 22 offerings, 32,593 enrollments. Target: withdraws after day d, for students still enrolled at d.

**Say:** "Universities want to flag students who are likely to withdraw. But a new course has no history. So the real question is not how well a model works on a random split, but how well it works on a course it has never seen, and which features keep working."

## Slide 2 — Prior work and research questions (50 s)
**On the slide:** Lim (2026): day 28, mixed AUROC 0.716 vs unseen 0.661, models not tuned, schedule explanation untested. RQ1 gap after tuning; RQ2 which representation transfers; RQ3 how much compute and how many features are needed.

**Say:** "I start from Lim's benchmark. Lim left two things open: the models were not tuned, and the explanation for why submission features hurt, that courses have different assessment schedules, was never tested. I ask three questions: how big is the gap when models are tuned, which feature representation transfers best, and can compression cut features and compute."

## Slide 3 — Data and setup (60 s)
**On the slide:** four representations A summary (20), B course-relative (12), C daily click matrix (up to 1,640), D PCA / PPCA of C. Mixed split: 5-fold grouped by student. Unseen: leave one course out, test-course students removed. Tuning inside training rows only. Cutoffs d = 0, 7, 14, 28, 42, 56.

**Say:** "I compare four ways to describe a student. A is a summary of activity and submissions. B expresses the same information relative to the student's own course, for example a click percentile among classmates. C is the raw daily click matrix, and D compresses it with PCA and probabilistic PCA. Everything is tuned using only the training courses, and no test-course student appears in training."

## Slide 4 — Finding 1: the gap depends on how you measure (60 s)
**On the slide:** course prior baseline pooled AUC 0.611 mixed vs 0.405 unseen. Per-course gap, LR ≈ 0 at every cutoff; LightGBM/RF 0.01–0.04 from d = 28. Figure: `fig2_mixed_vs_unseen.png`, `fig8_seed_robustness.png`.

**Say:** "A baseline that knows nothing about students gets 0.611 pooled AUC on a mixed split and 0.405 on unseen courses, just from base-rate differences between courses. So I compute AUC per course. Then logistic regression loses almost nothing on a new course. The tree models do lose 0.01 to 0.04, and that holds across five seeds and a larger tuning budget. Smaller trees lose less."

## Slide 5 — Finding 2: course-relative features (75 s)
**On the slide:** B − A on unseen courses: LR +0.018 at d = 28 and 56; trees better only up to d = 28, worse at d = 56 in 5/5 seeds. Counting courses: 4 of 7 courses, interval −0.002 to 0.033. GGG: A 0.524, B 0.597. Figure: `fig4_course_heatmap.png`.

**Say:** "Course-relative features help logistic regression, mostly in courses whose first assessment comes late, like GGG, where absolute submission counts mean nothing for the first 60 days. For the tree models the benefit disappears at day 56. And if I count courses rather than students, the evidence for B is suggestive, not conclusive: it wins in four of seven courses. I report that as a limit of having only seven courses."

## Slide 6 — Finding 3: compression does not help (60 s)
**On the slide:** at d = 28 (LR): B 0.632 with 12 features; C 0.553 with 1,080; PCA k=50 0.561; PPCA k=50 0.565. PPCA − A: −0.024 to −0.064, all six intervals exclude zero; below A in every one of four seeds. Figure: `fig3_perf_vs_features.png`, `fig6_tsne_by_course.png`.

**Say:** "The raw click matrix carries less signal than registration and submission information, and compressing it does not recover that. PPCA, which treats activity types a course does not have as missing, is the most course-neutral representation, but it does not predict better. Being less course-specific is not the same as transferring better."

## Slide 7 — Calibration and error analysis (60 s)
**On the slide:** Platt scaling brings pooled ECE from about 0.29 to 0.007–0.04, but per course the shift remains: GGG predicted 11.8% vs actual 7.9%. Leavers within 14 days: AUC 0.76–0.82. GGG: 74% of leavers (143 of 192) look like stayers by day 28. Figure: `fig5_reliability.png`, `fig7_score_distributions.png`.

**Say:** "A global calibrator cannot fix a base-rate shift between courses. The model finds students who are about to leave soon, but not those who leave much later. In GGG, three quarters of leavers look like stayers in the click data, so their reason for leaving is outside what the platform records."

## Slide 8 — Checks, limits, and use (60 s)
**On the slide:** 16 automated tests; shuffled-label control AUC 0.49; five seeds; larger tuning budget changes AUC by ≤ 0.009; past-only training lowers AUC by 0.005–0.035. Limits: one institution, 7 courses, compression seed-repeated only at d = 14, 28, 56, absolute AUC 0.60–0.66. Use: offer support, not penalties; demographics excluded.

**Say:** "I checked the pipeline with tests, a shuffled-label control that falls to chance, five seeds, and a time-ordered variant that shows the main results are mildly optimistic. The limits are one institution and seven courses, and absolute performance is modest, so this is a tool for deciding where to offer support, not for decisions about individual students."

---

## Recording checklist
- Keep each slide to its figure plus three lines of text.
- Say "per-course mean AUC" the first time you use AUC.
- Do not say "B transfers best". Say "B helps logistic regression; for trees it depends on the cutoff".
- Total target 7 minutes; trim slide 6 or 7 first if over time.
