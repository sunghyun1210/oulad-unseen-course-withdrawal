# Meeting with Dr. Jha — mid-project check-in (about 5 minutes)

Project: **Which Features Transfer? Summary, Course-Relative, and Compressed Representations for Early Withdrawal Prediction on Unseen Courses**
Data: OULAD, 7 courses, 22 offerings, 32,593 enrollments. Code and results: private GitHub repository (can be shared). Draft report: `docs/final report.docx`.

This follows your email: (1) progress since our last discussion, including how I addressed your feedback; (2) new experiments, results, or improvements; (3) current challenges and plans for completing the project. Details are in the tables doc "Meeting tables - Which Features Transfer?"; I only touch the key points here.
"AUC" = per-course mean AUC on unseen courses.

---

## 0. Quick reminder of the project (30 seconds)
- "Early-warning models for online courses are trained on past courses and used on new ones. My question is how well a withdrawal model works on a course it has never seen, and which student features keep working there."
- "At a cutoff day, I look at students still enrolled and predict whether they withdraw afterwards. I use six cutoffs: day 0, 7, 14, 28, 42 and 56. Day 28 is the fourth and day 56 is the last."
- "I start from Lim (2026): at day 28, AUROC 0.716 on a mixed split but 0.661 on unseen courses, with untuned models."

## 1. Progress since our last discussion, and how I addressed your feedback (1.5 minutes)

**Table A. Your feedback and status**

| Your feedback | Status | Note |
| --- | --- | --- |
| Reproduce Lim first | Done, partial | Mixed 0.707 vs 0.716; unseen 0.673 vs 0.661. Nothing tuned to match. |
| t-SNE visualization | Done | Per representation, coloured by course |
| PCA, PPCA, variance levels | Done | PCA at 90/95/99% and k = 10 to 100; PPCA fixed k only |
| LDA | Done | One component for a binary target, so a reference point |
| Novelty: accuracy, cost, parameters | Measured | Accuracy, compute time, number of features (proxy for parameters) |
| Second dataset, cross-dataset | **Not done** | See below |

- "The proposal started with two feature sets, summary and course-relative. After your feedback I added the raw click matrix and compressed versions of it. So now I compare four representations."

**Table B. The four representations**

| Name | What it is | Features |
| --- | --- | --- |
| A. Summary | Background, clicks, submissions, schedule | 20 |
| B. Course-relative | Same information relative to the student's own course (e.g. click percentile among classmates) | 12 |
| C. Click matrix | Clicks per day for 20 activity types | 520 to 1,640 |
| D. Compressed | C reduced by PCA, PPCA or LDA | 10 to 100 (LDA: 1) |

- "I also tuned all models using training courses only, and compared a mixed split against leaving one whole course out."
- "**What I did not do:** a second dataset. After our meeting I emailed that I would use leave-one-course-out over the 7 courses as the substitute. I did not get a reply, so I went ahead, and I will ask you about it at the end."

## 2. New experiments and results (2 minutes)
- "Four findings, each with what it means."

**Table C. Key results**

| Finding | Number | What it means |
| --- | --- | --- |
| 1. Logistic regression transfers; trees lose a little | Mixed-minus-unseen gap at day 28: LR 0.001, LightGBM 0.022, random forest 0.017 | A simple model keeps working on a new course; flexible models partly learn course-specific patterns |
| 2. Course-relative features (B) help logistic regression | B minus A: +0.018 at day 28 and 56, with 12 features instead of 20. For trees: about +0.011 at day 28, but −0.016 and −0.014 at day 56 | Helps most in courses with a late first assignment (GGG: 0.524 to 0.597). Counting courses, B wins in only 4 of 7, so suggestive, not established |
| 3. Compression does not help | Day 28, logistic regression: click matrix −0.062, PCA −0.054, PPCA −0.050 relative to A | The raw clicks carry less signal than registration and submission information; no gain in accuracy, features, or compute |
| 4. LDA is the weakest | 0.53 to 0.57, near chance from day 28 | It overfits the training labels |

- "One more point: pooled AUC is misleading here. A baseline that knows only each course's base rate gets 0.611 on the mixed split but 0.405 on unseen courses, so I use per-course AUC."
- "I also added checks: five seeds, a larger tuning budget, a shuffled-label control at 0.49 (chance), and a time-ordered variant."
- Optional figures if there is time: [fig2_mixed_vs_unseen.png](../results/figures/fig2_mixed_vs_unseen.png), [fig3_perf_vs_features.png](../results/figures/fig3_perf_vs_features.png).

## 3. Current challenges and plan to finish (1 minute)

**Challenges**
- "Only seven courses from one institution, so course-level statistical power is low."
- "Absolute AUC is modest, 0.60 to 0.66."
- "The benefit of B depends on the model and the cutoff."
- "The replication of Lim is only partial."
- "A time-ordered training variant lowers AUC by 0.005 to 0.035, so my main numbers are slightly optimistic."

**Plan**
- "Finalize the technical report in the course format."
- "Record the presentation; the script is ready."
- "A second dataset only if you think it is needed; otherwise it stays as future work."

## 4. Questions for you
1. "Is the project on the right track, or is there something important you want me to add?"
2. "Is evidence from seven courses at one institution acceptable if I state the limit clearly, or do you want a second dataset?"
3. "What format and length do you expect for the final report, and is there a limit for the recorded presentation?"
4. "Should I share the GitHub repository, and with which account?"

---

## If asked
- **Why mean of per-course AUCs?** Pooled AUC is inflated by base-rate differences between courses (0.611 mixed vs 0.405 unseen for a constant-prior baseline).
- **Leakage?** Features use records up to day d only (tested); test-course students are removed from training; PCA and PPCA are fitted on training rows only (tested); shuffled-label control gives 0.49.
- **Why does B reverse for trees at day 56?** Not established. Adding single absolute-schedule features helps a tree slightly at day 56, which fits the idea that trees use schedule information that B removes.
- **Is it good enough to use?** Per-course AUC 0.60 to 0.66: useful to prioritise outreach, not to decide about individual students; needs per-course calibration.
- **Why only partial Lim replication?** Mixed matches; unseen and PR-AUC differ, probably because of feature definitions. I did not tune to match.
- **Why not centre the project on dimensionality reduction?** Compression is one of four representations, and the result is negative, so it cannot carry the project alone.
- **Why no second dataset?** I proposed the substitute by email, got no reply, and I am asking today.
- **Fairness?** Demographics are excluded from models; a subgroup analysis is future work.
