# Presentation script (about 9 minutes, 10 slides) - slides/Lee_SungHyun_Slides.pdf

**Slide 1 - Title (0:15)**
Hello, I'm SungHyun Lee. My project asks which student features transfer when an early-warning model is used on a course it has never seen.

**Slide 2 - Problem and questions (0:50)**
Early-warning models are trained on past courses and then used on a new one. They are usually evaluated on random splits, which can look better than the real use case. Lim's 2026 benchmark on the Open University dataset shows this: AUROC 0.716 on mixed folds and 0.661 on unseen courses at day 28. I ask three questions. RQ1: how large is the gap when models are tuned? RQ2: which representation of a student transfers best? RQ3: do fewer features, through PCA, probabilistic PCA or LDA, keep the performance?

**Slide 3 - Data and setup (1:00)**
The data is OULAD: seven courses, 22 offerings, 32,593 enrollments. For a cutoff day d between 0 and 56, I predict who withdraws after d. I compare four representations: a summary set A with 20 features, a course-relative set B with 12 features, the daily click matrix C, and its compressions D. Models are logistic regression, LightGBM and random forest, tuned only inside the training courses. In the mixed setting, folds are grouped by student. In the unseen setting I train on six courses and test on the seventh. The main metric is the mean per-course AUC, because pooling courses mixes ranking with base-rate differences. I checked leakage: with shuffled labels the AUC is 0.49, and 16 automated tests pass.

**Slide 4 - RQ1 (1:00)**
For tuned logistic regression the gap between mixed and unseen is close to zero. For LightGBM and random forest it is about 0.01 to 0.04. A fixed-capacity sweep is consistent with a capacity explanation: a shallow forest has a gap of 0.002, a deep one 0.025. A larger tuning budget changes AUC by at most 0.009. My replication of Lim is partial: 0.707 and 0.673 against 0.716 and 0.661.

**Slide 5 - RQ2 (1:10)**
Course-relative features raise logistic-regression AUC by 0.018 at day 28 and 56, the same in all five seeds. For trees the gain appears at day 28 and reverses at day 56. Counted by offering, B wins 15 of 22. Counted by course, which is the unit that matters for transfer, B wins only 4 of 7 and the bootstrap interval includes zero. So the effect is small and not established. The largest gain is in GGG, whose first assessment is due on day 61: AUC goes from 0.524 to 0.597. Most of the gain comes from the percentile features.

**Slide 6 - RQ3 (1:00)**
PCA, PPCA and LDA are below the summary features at every cutoff. The raw click matrix is no better than PCA, so information loss is not the reason. PCA applied to the dense summary set gives the same AUC as the set itself, so fewer features are not harmful in themselves. The first component carries the signal; the second mostly encodes the course. This is consistent with the click matrix holding little course-independent signal.

**Slide 7 - Metrics (1:00)**
F1 is nearly uninformative here: flagging every student gives about the same F1 as the models. Accuracy is misleading because predicting nobody scores 0.83. If a course flags its top 20 percent, precision is 0.28 against 0.17 by chance, and 32 percent of leavers are found at day 28. The models find students who leave within 14 days, but not later leavers; in GGG, 74 percent of leavers look like stayers at day 28. The model can prioritise support. It cannot judge individuals.

**Slide 8 - Explainability (0:45)**
SHAP rankings are similar in training and in a new course, but the schedule feature n_due gains weight on the new course, from 0.08 to 0.21. Logistic-regression coefficients keep their sign for 92 percent of the B features. These are associations, not causal tests.

**Slide 9 - Additional tests (1:00)**
I ran further tests and report all of them. B still works when its reference distribution comes from 50 students or from the training courses only. Meta-features, CORAL alignment, course ensembles and trend features raise AUC of A by up to 0.013 and none helps B. Predicting withdrawal within 14 days gives AUC 0.71 to 0.77, but that is a different task. I also ran the same split protocol on two other datasets, KDD Cup 2015 and XuetangX, untuned and with one seed. The gap was again near zero, but B was not better than A there. Those datasets differ in outcome and features, so this is a supplementary check, not a replication.

**Slide 10 - Conclusion (0:50)**
Tuned logistic regression loses almost nothing on a new course; trees lose about 0.02. Course-relative features gave a small gain on OULAD that is not established at course level and did not appear on the other datasets. Compression lowered AUC in every seed. Absolute AUC is modest, between 0.60 and 0.66, and differences between representations are small. Limitations: one institution and seven courses, B uses the test offering's feature distribution, and the other datasets were run untuned with one seed. Future work: more courses and datasets, time-ordered evaluation and a formal subgroup analysis. AI-tool use is stated in the report, and code, seeds and versions are in the repository README. Thank you.
