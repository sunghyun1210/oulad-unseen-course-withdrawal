# Presentation script (13 slides, about 1,020 words: about 9.3 minutes at 110 words/min - read it aloud once and time yourself; the limit is 10 minutes)
Slides: slides/Lee_SungHyun_Slides.pptx (the same text is in each slide's speaker notes). Structure: Context (1-3) -> Setup (4-6) -> Results (7-11) -> Wrap-up (12), References (13). Each line is one sentence: a place to breathe or pause.

**Slide 1 - Title**
Hello, I'm SungHyun Lee.
This is my final project for CSC 586, Data Mining Methods.
It is about early-warning models: models that predict, early in a course, which students will withdraw.
My question: when such a model meets a brand-new course, how much does it lose, and what helps?

**Slide 2 - The situation**
Here is the situation.
A university knows who withdrew in past courses, so it trains a model on them.
But the model is meant for a new course, where nobody has withdrawn yet.
Random splits of students hide this problem, because the model has already seen every course.
My starting point is Lim's 2026 benchmark on Open University data.
Its AUROC, a ranking score where higher is better, drops from 0.716 on mixed splits to 0.661 on unseen courses.
I build on it by tuning the models and asking which description of a student transfers.
Earlier work, such as Boyer and Veeramachaneni, is in the references.

**Slide 3 - Three questions**
I ask three questions.
How large is the loss on an unseen course, when the models are tuned?
Which description of a student transfers best?
And do fewer features, from PCA or LDA, keep the performance?
I answer them after the setup.

**Slide 4 - Data and task**
The data is the Open University Learning Analytics Dataset: seven courses, 22 offerings, and 32,593 enrollments.
An offering is one run of a course in a semester.
At day d after the start, I predict which enrolled students will withdraw later, for cutoffs from day 0 to day 56.
The metric is AUC: the chance that a student who withdraws is ranked above one who stays.
0.5 is random guessing, so what matters is comparing the options under the same protocol.

**Slide 5 - How transfer is measured**
I use two evaluations.
In the mixed setting, students from all seven courses are split at random, so the model has seen every course.
In the unseen setting, I train on six courses and test on the seventh, and repeat for each course.
The gap is mixed AUC minus unseen AUC; a gap near zero means the model transfers.
I average the per-course AUCs, because pooling would mix ranking quality with withdrawal rates.
Tuning uses training courses only, and a shuffled-label check shows no leakage.

**Slide 6 - Four ways to describe a student**
I compare four ways to describe a student.
A is 20 summary features, such as active-day ratio, missed assessments and studied credits.
B has 12 course-relative features: instead of raw activity, it uses the student's percentile among classmates in the same offering.
So 120 clicks can mean different things in a heavy course and a light one.
B uses the unlabeled feature distribution of the test offering, never its outcomes.
C is the full day-by-click matrix, and D compresses it with PCA, probabilistic PCA or LDA.

**Slide 7 - Q1: the gap**
Question one: how large is the gap?
This chart shows the gap, so lower is better.
Blue is A, red is B; light shades are day 28, dark shades day 56.
For tuned logistic regression, the gap is close to zero.
For LightGBM and random forest, it is about 0.01 to 0.04.

**Slide 8 - Q2: course-relative features**
Question two: does describing students relative to their course help?
In this chart, B, in red, is slightly above A, in blue.
For logistic regression, B beats A by 0.018 AUC at day 28 and day 56, in all five seeds.
Counted by offering, B wins 15 of 22, but the course is what matters for transfer, and there it wins only 4 of 7, with an interval that includes zero.
So the effect is small and not established.
It is largest in course GGG, whose first assessment is due late, on day 61.
In a cold-start test, with few students on day one, percentiles from only 50 students gave the same gain.

**Slide 9 - Q3: compression**
Question three: can compression keep the performance?
No.
The dotted lines are the summary features, and PCA, probabilistic PCA and LDA stay below them at every cutoff.
Is that because compression throws information away?
I don't think so: the raw click matrix, with no compression, is just as low, 0.553 against 0.561 for PCA.
As a control, PCA on the summary features themselves gives the same AUC, so fewer features are not harmful in themselves.
This is consistent with the click matrix holding little course-independent signal.

**Slide 10 - What it can do in practice**
F1 is nearly uninformative, because flagging every student gives about the same F1.
A more useful view: flagging the top 20 percent of a course at day 28 gives precision 0.28 against 0.17 by chance, and finds 32 percent of the students who withdraw.
But in course GGG, 74 percent of them look like students who stay at day 28.
So the model can help prioritise support, but it cannot judge individuals.

**Slide 11 - Do the findings hold elsewhere?**
I also checked whether this holds elsewhere.
On two other course datasets, KDD Cup 2015 and XuetangX (쉬에탕 엑스), run untuned with one seed, the gap was again near zero.
But the course-relative features, B, were not better than the summary features, A.
They differ in outcome and features, so this is not a replication.
On OULAD, four more ideas, such as CORAL alignment, did not help B.
SHAP (샵), which shows how much each feature contributes to a prediction, suggests why trees lose more.
The feature n_due (엔 듀), which represents the number of assessments already due, gains weight on a new course, from 0.08 to 0.21.

**Slide 12 - Summary**
Back to the question in the title: how much is lost on a new course, and what helps?
With a tuned logistic regression, almost nothing; with trees, about 0.02 AUC.
Course-relative features help a little, but not reliably across courses, and compression does not help.
So the practical message is modest: start with a simple tuned model, and evaluate by holding out whole courses.
Two limits: one institution with seven courses, and other datasets run untuned with one seed.
So next, more courses and institutions, to test the course-relative gain course by course.
Also time-ordered evaluation, because in real use a model trained on past terms is applied to the next one.
And a formal subgroup analysis, because AUC and flag rates differed by age, education and area deprivation, and I could not test whether that is unfair.
Thank you.

**Slide 13 - References**
(No narration. Leave this slide on screen for a few seconds after "Thank you". The same sources are cited in the report.)
