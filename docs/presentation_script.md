# Presentation script (12 slides, about 8 minutes at 140 words/min - read it aloud once to check the time)
Slides: slides/Lee_SungHyun_Slides.pptx (the same text is in each slide's speaker notes). Structure: Context (1-3) -> Setup (4-6) -> Results (7-11) -> Wrap-up (12).

**Slide 1 - Title**
Hello, I'm SungHyun Lee. My question is simple: when an early-warning model built on past courses meets a brand-new course, how much does it lose, and does a different way of describing students help?

**Slide 2 - The situation**
Here is the situation. A university has past courses where it knows who withdrew. It trains a model on them, and wants to use it on a new course where nobody has withdrawn yet. Most studies evaluate on random splits of students, which mixes all courses together and can look better than this real use case. For example, Lim's 2026 benchmark on the Open University dataset reports an AUROC of 0.716 on mixed splits but 0.661 on unseen courses. Earlier work on transferring prediction models across courses, by Boyer and Veeramachaneni, Ding and colleagues, and Swamy and colleagues, motivates this question.

**Slide 3 - Three questions, short answers**
Before the details, here are my three questions with the short answers. First: how large is the loss on an unseen course when models are properly tuned? For logistic regression it is about zero, for tree models about 0.02 AUC. Second: which description of a student transfers best? Course-relative features give a small gain for logistic regression, but it is not established across courses. Third: do fewer features from PCA or LDA keep the performance? No, compression lowered AUC. Now I will show how I tested each one.

**Slide 4 - Data and task**
The data is the Open University Learning Analytics Dataset: seven courses, 22 offerings, and 32,593 student enrollments. The task is: at day d after the course starts, which students who are still enrolled will withdraw later? I test cutoffs from day 0 to day 56. The main metric is AUC: the chance that a student who leaves is ranked above one who stays. A value of 0.5 is random guessing. The values here are modest, around 0.6 to 0.65, so what matters is comparing methods under the same protocol.

**Slide 5 - How transfer is measured**
To measure transfer I use two evaluations. In the mixed setting, students from all seven courses are split at random, grouped by student, so the model has seen every course. In the unseen setting, I train on six courses and test on the seventh, and repeat for each course. The gap is mixed AUC minus unseen AUC; a gap near zero means the model transfers. I average the per-course AUCs, because pooling courses would mix ranking quality with differences in withdrawal rates. All tuning happens inside the training courses only, and a shuffled-label check gives an AUC of 0.49, so there is no sign of leakage.

**Slide 6 - Four ways to describe a student**
I compare four ways to describe a student. A is a summary of 20 features, such as active-day ratio, missed assessments and studied credits. B has 12 course-relative features: instead of raw activity it uses the student's percentile among classmates in the same offering. The idea is that 120 clicks means different things in a heavy course and a light one. Note that B uses the unlabeled feature distribution of the test offering, never its outcomes. C is the full day-by-click matrix, and D compresses it with PCA, probabilistic PCA or LDA.

**Slide 7 - Q1: the gap**
Question one: how large is the gap? This chart shows the gap, so lower means better transfer. For tuned logistic regression it is close to zero. For LightGBM and random forest it is about 0.01 to 0.04. A capacity sweep is consistent with this: a shallow forest loses 0.002, a deep one 0.025. Spending more on tuning changes AUC by at most 0.009. My replication of the earlier benchmark is partial: I get 0.707 and 0.673 against their 0.716 and 0.661.

**Slide 8 - Q2: course-relative features**
Question two: does describing students relative to their course help? For logistic regression, B beats A by 0.018 AUC at day 28 and day 56, in all five seeds. For trees the gain appears at day 28 and reverses at day 56. Counted by offering, B wins 15 of 22. But the unit that matters for transfer is the course, and there B wins only 4 of 7, with a bootstrap interval that includes zero. So the effect is small and not established. The largest gain is in GGG, whose first assessment is due late, on day 61. A cold-start test shows the percentiles can be computed from as few as 50 students of the new course.

**Slide 9 - Q3: compression**
Question three: can compression keep the performance? No. PCA, probabilistic PCA and LDA are below the summary features at every cutoff. The raw click matrix is no better than PCA, so the loss is not caused by compression itself. PCA applied to the dense summary features performs the same as the features, so fewer features are not harmful in themselves. Only the first component carries signal, and the second mostly encodes which course a student is in. This is consistent with the click matrix holding little course-independent signal.

**Slide 10 - What it can do in practice**
What can such a model do in practice? F1 is nearly uninformative, because flagging every student gives about the same F1. Accuracy is misleading, since predicting nobody scores 0.83. A more useful view: if a course flags its top 20 percent of students at day 28, precision is 0.28 against 0.17 by chance, and 32 percent of leavers are found. The model finds students who leave within 14 days, but not later leavers; in GGG, 74 percent of leavers look like stayers at day 28. So it can help prioritise support, but it cannot judge individuals.

**Slide 11 - Do the findings hold elsewhere?**
I also checked whether these findings hold elsewhere, and I report everything I ran. On two other course datasets, KDD Cup 2015 and XuetangX, run untuned with one seed, the gap was again near zero, but B was not better than A. These datasets differ in outcome and features, so this is a supplementary check, not a replication. On OULAD, meta-features, CORAL alignment, course ensembles and trend features raised A by at most 0.013 and did not help B. SHAP suggests why trees lose more: the schedule feature n_due rises in importance from 0.08 to 0.21 on a new course. These are associations, not causal tests.

**Slide 12 - Conclusion**
To conclude. One: a tuned logistic regression loses almost nothing on a new course; trees lose about 0.02. Two: course-relative features give a small gain on OULAD that is not established at course level and did not appear on the other datasets. Three: compression lowered AUC in every seed. Absolute AUC stays modest, 0.60 to 0.66, so a simple tuned model is a reasonable baseline, and evaluation should hold out whole courses. Limitations: one institution and seven courses, B uses the test offering's feature distribution, and the other datasets were run untuned with one seed. Future work: more courses, time-ordered evaluation and a formal subgroup analysis. AI-tool use is stated in the report; code, seeds and versions are in the README. Thank you.
