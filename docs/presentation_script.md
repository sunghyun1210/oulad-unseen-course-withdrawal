# Presentation script (13 slides, about 1,350 words; roughly 9.6 minutes at 140 words/min, about 8.7 at 155 at 140 words/min plus pauses - read it aloud once to check the time)
Slides: slides/Lee_SungHyun_Slides.pptx (the same text is in each slide's speaker notes). Structure: Context (1-3) -> Setup (4-6) -> Results (7-11) -> Wrap-up (12), References (13). Each line is one sentence: a place to breathe or pause.

**Slide 1 - Title**
Hello, I'm SungHyun Lee.
This is my final project for CSC 586, Data Mining Methods.
It is about early-warning models: models that predict, early in a course, which students are likely to withdraw.

My question is this.
When such a model, built on past courses, meets a brand-new course, how much does it lose?
And does a different way of describing students help?

**Slide 2 - The situation**
Here is the situation.
A university knows who withdrew in past courses, so it trains a model on them.
But the model is meant for a new course, where nobody has withdrawn yet.
Random splits of students hide this problem, because the model has already seen every course.
My starting point is Lim's 2026 benchmark on this Open University data.
Its AUROC, a ranking score where higher is better, drops from 0.716 on mixed splits to 0.661 on unseen courses.
Lim also found that submission features hurt, and suggested different assessment schedules as the reason, without testing it.
I build on it: I tune the models, and ask which description of a student transfers.
Earlier work on transfer across online courses, such as Boyer and Veeramachaneni, is listed in the references at the end.
So my question is: how much is lost, and what helps?

**Slide 3 - Three questions**
I ask three questions.
Question one: how large is the loss on an unseen course, when the models are properly tuned?
Question two: which description of a student transfers best?
Question three: do fewer features, from PCA or LDA, keep the performance?
I will answer them one by one, after the setup.

**Slide 4 - Data and task**
The data is the Open University Learning Analytics Dataset.
It has seven courses, 22 offerings, and 32,593 student enrollments.
An offering is one run of a course in a given semester.
The task is this: at day d after the course starts, which students still enrolled will withdraw later?
I test cutoffs from day 0 to day 56.
The main metric is AUC: the chance that a student who withdraws is ranked above one who stays.
A value of 0.5 is random guessing.
The values here are modest, around 0.6 to 0.65, so what matters is comparing the options under the same protocol.

**Slide 5 - How transfer is measured**
To measure transfer I use two evaluations.
In the mixed setting, students from all seven courses are split at random, so no student is in both parts, but the model has seen every course.
In the unseen setting, I train on six courses and test on the seventh, and repeat for each course.
The gap is mixed AUC minus unseen AUC.
A gap near zero means the model transfers.
I average the per-course AUCs, because pooling courses would mix ranking quality with differences in withdrawal rates.
All tuning happens inside the training courses only.
And a shuffled-label check gives an AUC of 0.49, so there is no sign of leakage.

**Slide 6 - Four ways to describe a student**
I compare four ways to describe a student.
A is a summary of 20 features, such as active-day ratio, missed assessments and studied credits.
B has 12 course-relative features.
Instead of raw activity, it uses the student's percentile among classmates in the same offering.
The idea is that 120 clicks means different things in a heavy course and a light one.
Note that B uses the unlabeled feature distribution of the test offering, never its outcomes.
C is the full day-by-click matrix.
D compresses it with PCA, probabilistic PCA or LDA.

**Slide 7 - Q1: the gap**
Question one: how large is the gap?
This chart shows the gap, so lower means better transfer.
Blue bars are A, red bars are B; the light shades are day 28, the dark shades day 56.
For tuned logistic regression, it is close to zero.
For LightGBM and random forest, it is about 0.01 to 0.04.
A test with fixed model size is consistent with this: a shallow forest loses 0.002, a deep one 0.025.
Spending more on tuning changes AUC by at most 0.009.

**Slide 8 - Q2: course-relative features**
Question two: does describing students relative to their course help?
In this chart, B, in red, is slightly above A, in blue.
For logistic regression, B beats A by 0.018 AUC at day 28 and day 56, in all five seeds.
For trees, the gain appears at day 28 and reverses at day 56.
Counted by offering, B wins 15 of 22.
But the unit that matters for transfer is the course, and there B wins only 4 of 7, with a bootstrap interval that includes zero.
So the effect is small and not established.
The largest gain is in course GGG, whose first assessment is due late, on day 61.
A cold-start test, with few students on day one: percentiles from only 50 students gave the same gain.

**Slide 9 - Q3: compression**
Question three: can compression keep the performance?
No.
In this chart, the dotted lines are the summary features.
PCA, probabilistic PCA and LDA stay below them at every cutoff.
Is that because compression throws information away?
I don't think so, because the raw click matrix, with no compression, is just as low: 0.553, against 0.561 for PCA.
As a control, I applied PCA to the summary features themselves.
The result is the same as before, so fewer features are not harmful in themselves.
Inside the click matrix, only the main direction of variation carries signal; the next one mostly reflects the course.
This is consistent with the click matrix holding little course-independent signal.

**Slide 10 - What it can do in practice**
What can such a model do in practice?
F1 is nearly uninformative, because flagging every student gives about the same F1, and accuracy is misleading, since predicting nobody scores 0.83.
This precision-recall chart shows it: the A and B models stay above the dotted chance line, and the click-matrix models do not.
A more useful view: if a course flags its top 20 percent of students at day 28, precision is 0.28 against 0.17 by chance, and 32 percent of the students who withdraw are found.
But in course GGG, 74 percent of the students who withdraw look like students who stay at day 28.
So it can help prioritise support, but it cannot judge individuals.

**Slide 11 - Do the findings hold elsewhere?**
I also checked whether these findings hold elsewhere.
I ran the same protocol on two other course datasets, untuned and with one seed: KDD Cup 2015, and XuetangX (쉬에탕 엑스).
The gap was again near zero.
But the course-relative features, B, were not better than the summary features, A.
These datasets differ in outcome and features, so this is a supplementary check, not a replication.
On OULAD, I tried four more ideas, such as CORAL alignment and course ensembles.
They raised A by at most 0.013, and did not help B.
Finally, SHAP (샵), which shows how much each feature contributes to a prediction, suggests why trees lose more.
One schedule feature, n_due (엔 듀), which represents the number of assessments already due, becomes more important on a new course: from 0.08 to 0.21.
These are associations, not causal tests.

**Slide 12 - Conclusion**
Let me return to the question in the title: how much is lost on a new course, and what helps?
With a tuned logistic regression, almost nothing; with tree models, about 0.02 AUC.
Course-relative features help a little, but not reliably across courses.
Compressing the click matrix does not help.
So the practical message is modest: start with a simple tuned model, and evaluate by holding out whole courses.
Two limits: one institution with seven courses, and the other datasets were run untuned with one seed.
These limits point to what I would do next.
First, more courses and institutions. With only seven, I could not show whether the benefit of course-relative features holds up course by course.
Second, time-ordered evaluation. In real use, a model trained on past terms is applied to the next one, but my held-out courses are not always later than the training courses.
Third, a formal subgroup analysis. AUC and flag rates differed by age, education and area deprivation, but I could not test whether those differences are real, or unfair to some students. That matters before any use on real students.
Finally, I would rerun the other two datasets with tuning and several seeds.
Thank you.

**Slide 13 - References**
(No narration. Leave this slide on screen for a few seconds after "Thank you". The same sources are cited in the report.)
