"""Generates the five report notebooks in notebook/ (they only read cached data and saved results)."""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebook"
OUT.mkdir(exist_ok=True)
SETUP = '''import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebook" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from common import CACHE, DATA, RESULTS, KEY, load_enrollments, risk_set
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
FIG = RESULTS / "figures"'''


def nb(name, cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(n, OUT / name)


md = lambda s: ("md", s.strip())
code = lambda s: ("code", s.strip())

# ------------------------------------------------------------------ 01
nb("01_data_setup.ipynb", [
    md("""# 01. Data setup and integrity checks
**Goal**: load the seven OULAD tables, check that the counts match the official description and Lim (2026), and cache the 454 MB click log as a daily table.
The heavy aggregation (`src/s01_setup.py`) was run once; this notebook reads the cache and checks it."""),
    code(SETUP),
    md("## 1. Enrollments and counts"),
    code("""enr = load_enrollments()
print("enrollments", len(enr), "| students", enr.id_student.nunique(), "| offerings", enr.pres.nunique(), "| courses", enr.code_module.nunique())
assert len(enr) == 32593 and enr.id_student.nunique() == 28785 and enr.pres.nunique() == 22
print("final result distribution:"); print(enr.final_result.value_counts())
print("Withdrawn share: %.3f" % enr.withdrawn.mean())
enr.head()"""),
    md("""**Check**: the counts (32,593 enrollments, 28,785 students, 22 offerings) match the official figures. `OULAD.names` says "32,953", which is a typo; the data have 32,593 rows.

## 2. Students with inconsistent labels"""),
    code("""bad_a = enr[(enr.withdrawn == 1) & enr.date_unregistration.isna()]
bad_b = enr[(enr.withdrawn == 0) & enr.date_unregistration.notna()]
print("Withdrawn but no unregistration date:", len(bad_a), "| not Withdrawn but has a date:", len(bad_b), "| total", len(bad_a) + len(bad_b),
      "(%.2f%%)" % (100 * (len(bad_a) + len(bad_b)) / len(enr)))
print("unregistered before the course started (day < 0):", int((enr.date_unregistration < 0).sum()))"""),
    md("These 102 enrollments are **excluded**: the withdrawal day is unknown or the label contradicts the date (0.3% of all rows). The 2,678 students who unregistered before the start never enter a risk set."),
    md("## 3. Cached click log"),
    code("""daily = pd.read_parquet(CACHE / "daily_clicks.parquet")
print("aggregated table", daily.shape, "| day range", daily.date.min(), "to", daily.date.max(), "| activity types", daily.activity_type.nunique())
print("raw click rows: 10,655,280 (asserted in s01 while aggregating)")
print("total clicks:", int(daily.sum_click.sum()))
daily.head()"""),
    md("""## 4. Risk-set definition (fixed)
The prediction population at cutoff d is every student **registered on or before day d and not unregistered on or before day d**. The label is "withdraws after day d".
The proposal's 24.0% (d=0) matches this definition exactly."""),
    code("""full = enr[(enr.date_registration.fillna(-1e4) <= 0) & ~(enr.date_unregistration <= 0)]
print("proposal definition, before dropping inconsistent labels, d=0 withdrawal rate: %.3f (n=%d)" % (full.withdrawn.mean(), len(full)))
rows = []
for d in [0, 14, 28, 56]:
    rs = risk_set(enr, d)
    rows.append({"d": d, "n": len(rs), "withdraw_rate": round(rs.withdrawn.mean(), 3)})
pd.DataFrame(rows)"""),
])

# ------------------------------------------------------------------ 02
nb("02_eda.ipynb", [
    md("""# 02. Exploratory data analysis
Per-course withdrawal rates, risk sets by cutoff, and assessment schedules. The main point: **courses differ a lot.**"""),
    code(SETUP),
    md("## 1. Course profile"),
    code("""enr = load_enrollments()
asm = pd.read_parquet(CACHE / "assessments.parquet")
vle = pd.read_csv(DATA / "vle.csv", na_values=["?"])
first_due = asm[asm.assessment_type != "Exam"].groupby("code_module").date.min()
tab = pd.DataFrame({
    "enrollments": enr.groupby("code_module").size(),
    "offerings": enr.groupby("code_module").code_presentation.nunique(),
    "withdrawal_rate": enr.groupby("code_module").withdrawn.mean().round(3),
    "first_assessment_due_day": first_due,
    "activity_types": vle.groupby("code_module").activity_type.nunique(),
})
tab"""),
    code("""fig, axs = plt.subplots(1, 3, figsize=(11, 3))
tab["withdrawal_rate"].plot.bar(ax=axs[0], color="#d62728"); axs[0].set_title("withdrawal rate")
tab["first_assessment_due_day"].plot.bar(ax=axs[1], color="#1f77b4"); axs[1].set_title("first non-exam assessment due (day)")
tab["activity_types"].plot.bar(ax=axs[2], color="#2ca02c"); axs[2].set_title("# activity types")
plt.tight_layout(); plt.show()"""),
    md("GGG has the lowest withdrawal rate (11.5%) and the latest first assessment (day 61). CCC has the highest withdrawal rate (44.5%)."),
    md("## 2. Risk sets by cutoff (after label cleaning)"),
    code("""rs = pd.read_csv(RESULTS / "eda_riskset.csv")
print(rs[rs.module.isna()][["d", "n", "withdraw_rate"]].round(3).to_string(index=False))
rs[rs.module.notna()].pivot(index="module", columns="d", values="withdraw_rate").round(3)"""),
    md("As time passes, students who already left drop out of the risk set, so the withdrawal rate among those remaining falls (23.7% to 15.1%). The size of the drop differs by course."),
    md("## 3. Non-exam assessments due by day d"),
    code("""a = asm[asm.assessment_type != "Exam"]
pd.DataFrame({f"d<={d}": a[a.date <= d].groupby("code_module").size() for d in [14, 28, 56]}).reindex(sorted(enr.code_module.unique())).fillna(0).astype(int)"""),
    md("""**Key finding**: GGG has **zero** assessments due by day 56, and EEE has zero by day 28. For those courses submission features carry no information during that window, and because the window differs by course, submission features transfer poorly between courses."""),
])

# ------------------------------------------------------------------ 03
nb("03_features.ipynb", [
    md("""# 03. Feature construction (A summary / B course-relative / C click matrix / D compressed)
All features use only records dated **on or before d**. Assessment scores are not used because the data do not record when a grade became visible."""),
    code(SETUP + "\nimport evalkit as ek\nfrom features import A_COLS, B_COLS"),
    code("""meta, f, C = ek.load(28)
print("d=28: students", len(meta), "| A", len(A_COLS), "| B", len(B_COLS), "| C", C.shape[1], "(20 activity types x 54 days)")
print("structurally missing share of C (activity type absent in that course): %.3f" % np.isnan(C).mean())
print("\\nA:", A_COLS); print("\\nB:", B_COLS)"""),
    md("""## Design
- **A summary**: registration info, total and recent clicks, active days, submitted and late assessments, **plus the schedule-dependent `n_due` and `n_missed`**.
- **B course-relative**: percentiles and z-scores among students of the same course offering, and the share of due assessments that were submitted. It is meant to remove the effect of the course schedule.
- **C click matrix**: log clicks by activity type and day. A type that the course does not have is **missing**, not zero (37.8% of cells).
- **D compressed**: C reduced with PCA or PPCA (EM, handles missing values). Fitted on **training courses only**.

## Course means (does B reduce differences between courses?)"""),
    code("""cols = ["log_total_clicks", "active_days", "n_due", "n_sub", "submitted_share", "no_assessment_due"]
f.assign(module=meta.code_module.values).groupby("module")[cols].mean().round(2)"""),
    md("`n_due` (a feature of A) differs strongly between courses (0 for EEE and GGG). The `rel_*_pct` features of B have the same 0–1 range in every course."),
    code("""print(f[["rel_total_clicks_pct", "rel_active_days_pct"]].groupby(meta.code_module.values).mean().round(3))"""),
    md("## Leakage checks (the automated tests check the same things)"),
    code("""from sklearn.decomposition import PCA
names = pd.read_csv(CACHE / "Cnames_d28.csv").iloc[:, 0]
days = names.str.split("|").str[1].astype(int)
print("day range of the columns of C:", days.min(), "to", days.max(), "(never beyond d=28)")
tr, te, _ = ek.unseen_splits(meta)[2]
print("test course:", set(meta.code_module.values[te]), "| also in train?", set(meta.code_module.values[te]) & set(meta.code_module.values[tr]))
print("students shared by train and test:", len(set(meta.id_student.values[tr]) & set(meta.id_student.values[te])))"""),
    md("## The click matrix does not compress to a few dozen components"),
    code("""for d in [0, 28, 56]:
    Cz = np.nan_to_num(np.load(CACHE / f"C_d{d}.npy"))
    p = PCA(min(450, Cz.shape[1] - 1), svd_solver="randomized", random_state=0).fit(Cz)
    cs = np.cumsum(p.explained_variance_ratio_)
    print(f"d={d}: columns {Cz.shape[1]} | 90%: {int(np.searchsorted(cs, .90)+1)} components | 95%: {int(np.searchsorted(cs, .95)+1)} | variance explained by 450: {cs[-1]:.3f}")"""),
    md("Contrary to the proposal's expectation of \"dozens\" of components, 90% of the variance needs 80–290 components, because daily clicks are noisy. For this reason fixed sizes (k = 10, 20, 50, 100) were compared as well."),
])

# ------------------------------------------------------------------ 04
nb("04_models_cv.ipynb", [
    md("""# 04. Models and evaluation protocol
This notebook **explains the protocol and shows the saved results.** The training itself (`src/s04_run.py`, 48 jobs, several hours) is not rerun here.

## Protocol
| Item | Setting |
| --- | --- |
| Cutoffs | d = 0, 14, 28, 56 |
| Mixed | stratified 5-fold grouped by student, all courses together |
| Unseen | one course held out, train on the other six, **test-course students removed from training** |
| Models | LR (L2), LightGBM, random forest (A and B only), plus baselines (course prior, total-clicks LR, registration-only LR) |
| Tuning | **inside training rows only** (unseen: course-grouped 3-fold; mixed: student-grouped 3-fold), mean PR-AUC |
| Calibration | Platt calibrator fitted on out-of-fold training predictions, applied to the test course |
| Imbalance | class weights (LR, RF) / scale_pos_weight (LightGBM) |"""),
    code(SETUP),
    md("## 1. Replication of Lim (2026), checked first"),
    code("""rep = pd.read_csv(RESULTS / "replication_lim.csv").round(3)
rep"""),
    md("""| | Mine | Lim |
| --- | --- | --- |
| operational mixed AUROC | 0.707 | 0.716 |
| operational unseen AUROC | 0.673 | 0.661 |

The mixed value is within the ±0.01 tolerance; the unseen value is +0.012, slightly outside it. The gap is smaller in my replication (0.034 vs 0.055). Lim's finding that submission features lower PR-AUC was not reproduced (0.603 to 0.608), while the worsening of Brier score and ECE was. **Nothing was tuned to force a match.**"""),
    md("## 2. Pooled score vs per-course score"),
    code("""pooled = pd.read_csv(RESULTS / "pooled_metrics.csv")
macro = pd.read_csv(RESULTS / "macro_gap.csv")
print("Pooled AUC of the course-prior baseline (a near-constant prediction):")
print(pooled[(pooled.d == 28) & (pooled.rep == "prior")][["setting", "roc_auc"]].round(3).to_string(index=False))"""),
    md("""A near-constant prediction gets a pooled AUC of **0.611 in the mixed setting and 0.405 in the unseen setting**. Pooled AUC is strongly affected by base-rate differences between courses. For this reason the **mean of per-course AUCs (macro)** is the primary metric."""),
    code("""sel = ["A", "B", "C", "D_pca_k50", "D_ppca_k50", "clicks_only", "reg_only"]
t = macro[(macro.d == 28) & macro.rep.isin(sel) & macro.model.isin(["LR", "LGBM", "RF"])]
t.pivot_table(index="rep", columns="model", values=["macro_auc_mixed", "macro_auc_unseen", "macro_auc_gap"]).round(3).reindex(sel)"""),
    md("For LR the per-course gap is 0.000–0.008, essentially none. The tree models (LightGBM, RF) show 0.015–0.020 for A and B: they adapt more to the training courses' context."),
    md("## 3. By cutoff (unseen, per-course AUC)"),
    code("""x = macro[macro.rep.isin(["A", "B", "C", "D_pca_k50", "D_ppca_k50"]) & macro.model.isin(["LR", "LGBM"])]
x.pivot_table(index=["rep", "model"], columns="d", values="macro_auc_unseen").round(3)"""),
    md("## 4. Efficiency (features and time, d=28, unseen)"),
    code("""e = pooled[(pooled.d == 28) & (pooled.setting == "unseen") & pooled.rep.isin(["A", "B", "C", "D_pca_k50", "D_ppca_k50"]) & pooled.model.isin(["LR", "LGBM"])]
e[["rep", "model", "n_features", "pr_auc", "brier_cal", "ece_cal", "fit_s", "pred_s", "transform_s"]].round(3)"""),
    md("`transform_s` is the total over the 7 folds. B has 12 features, trains in 0.4 s (LR), and is the most accurate."),
    md("## 5. Limitations\nThe tuning budget was reduced (LightGBM 4, RF 3, LR 4 configurations) and RF was run only on A and B. PPCA was fitted once at k=100 and truncated (an approximation). The lower tree-model results may partly reflect under-tuning."),
])

# ------------------------------------------------------------------ 05
nb("05_analysis.ipynb", [
    md("""# 05. Results: RQ1 to RQ3 and course-level explanations
This notebook reads the saved result tables and figures and interprets them."""),
    code(SETUP),
    md("""## RQ1. Mixed vs unseen gap (after tuning)"""),
    code("""display(Image(str(FIG / "fig2_mixed_vs_unseen.png")))
macro = pd.read_csv(RESULTS / "macro_gap.csv")
macro[(macro.rep.isin(["A", "B"])) & macro.model.isin(["LR", "LGBM"])].pivot_table(index=["rep", "model"], columns="d", values="macro_auc_gap").round(3)"""),
    md("""**Interpretation**: measured per course, the gap of LR is close to zero (at most 0.010). LightGBM has a gap that is near 0 at d=0 and grows to 0.023 (A) and 0.038 (B) at d=56. Pooled AUC makes the gap look larger because the mixed split lets the model learn the course-level withdrawal rates.

## RQ2. Which representation transfers best?"""),
    code("""display(Image(str(FIG / "fig1_macro_auc_by_rep.png")))
ci = pd.read_csv(RESULTS / "bootstrap_contrasts.csv")
ci["significant"] = np.where((ci.lo > 0) | (ci.hi < 0), "*", "")
ci[(ci.setting == "unseen") & ci.contrast.isin(["B - A", "D_ppca_k50 - D_pca_k50", "D_ppca_k50 - A"])].round(3)"""),
    md("""**Interpretation**
- B − A for LR: no difference at d=14 (+0.001), but +0.018 at d=28 and d=56 (95% interval excludes 0). For LightGBM it is not consistent.
- D is 0.045–0.066 below A (all significant). Compression did not preserve performance.
- PPCA − PCA is mostly not significant. The expectation that PPCA is better was not supported.

### By course"""),
    code("""display(Image(str(FIG / "fig4_course_heatmap.png")))
tr = pd.read_csv(RESULTS / "course_traits.csv")
tr[tr.d == 28].round(3)"""),
    code("""for d in (14, 28, 56):
    t = tr[tr.d == d]
    print(d, "rank correlation of the B-minus-A gain with the first assessment day:", round(t.B_minus_A.corr(t.first_due_day, method="spearman"), 2), "(n=7, descriptive)")"""),
    md("""**Interpretation**: the gain of B is concentrated in GGG (+0.073) and EEE (+0.040), the courses with the latest first assessment. The rank correlation between the gain and the first assessment day is about 0.7 (with only 7 courses this is descriptive, not conclusive).

## RQ3. Features and time"""),
    code("""display(Image(str(FIG / "fig3_perf_vs_features.png")))
display(Image(str(FIG / "fig6_tsne_by_course.png")))
pd.read_csv(RESULTS / "tsne_course_separability.csv", index_col=0).round(3)"""),
    md("""**Interpretation**: compressed representations are less accurate than A and B even though they have fewer features than C. The share of students whose course can be identified from the representation (nearest-neighbour test) is 72% for A, 61% for B, 51% for PCA and 41% for PPCA (chance 24%). PPCA gives the most course-neutral representation, but with lower predictive power.

## Probability calibration"""),
    code("""display(Image(str(FIG / "fig5_reliability.png")))
p = pd.read_csv(RESULTS / "pooled_metrics.csv")
p[(p.d == 28) & (p.setting == "unseen") & p.rep.isin(["A", "B"]) & (p.model == "LR")][["rep", "ece_raw", "ece_cal", "brier_raw", "brier_cal"]].round(3)"""),
    md("""**Interpretation**: raw probabilities of a class-weighted model are not calibrated (ECE about 0.29). After Platt scaling the pooled ECE is 0.01–0.03, but **a course-level shift remains**: CCC is under-predicted and GGG is over-predicted.

## SHAP: important features in training courses vs the held-out course"""),
    code("""sh = pd.read_csv(RESULTS / "shap_train_vs_heldout.csv")
for (h, r), g in sh.groupby(["held_out", "rep"]):
    rho = g.shap_train.rank().corr(g.shap_heldout.rank())
    print(h, r, "rank correlation %.2f" % rho, "| held-out top 3:", list(g.nlargest(3, "shap_heldout").feature))"""),
    md("""**Interpretation**: for A, the schedule-dependent `n_due` becomes a top feature in held-out GGG and EEE (it was not a top feature in the training courses). For B, `rel_nsub_pct` is the first feature in both training and held-out courses for GGG and EEE; for CCC the first held-out feature changes to `late_share`.

## Error analysis: GGG and the other courses"""),
    code("""display(Image(str(FIG / "fig7_score_distributions.png")))
t = pd.read_csv(RESULTS / "error_course_table.csv")
t[t["rep"] == "B"].round(3)"""),
    code("""h = pd.read_csv(RESULTS / "error_horizon_table.csv")
h[h.rep == "B"].pivot(index="module", columns="horizon", values="auc_vs_stayers").round(3)"""),
    md("""**Interpretation**
- When the top 10% of scores are flagged, the withdrawal rate among them is about 1.9–2.2 times the course average in most courses, but only **1.25 times in GGG** and 1.4 times in CCC.
- **Imminent leavers are found well**: students who leave within 14 days are separated from stayers with AUC 0.76–0.82 in BBB, DDD, EEE and FFF. For students who leave much later the AUC is 0.59–0.64.
- 74% of GGG leavers have activity by day 28 that is almost the same as stayers (total clicks 3.46 vs 3.55). Their withdrawal is **not visible in click data**."""),
    code("""pd.read_csv(RESULTS / "error_ggg_profile.csv", index_col=0).round(2)"""),
    md("""## Conclusions
1. The gap reported by pooled metrics is mostly an artifact; per course, LR transfers to a new course with almost no loss.
2. Course-relative features (B) help logistic regression most, especially for courses with a late assessment schedule. For tree models the benefit holds only up to d = 28 (notebook 06).
3. Compressing the click matrix (PCA, PPCA) gave no benefit in accuracy or time.
4. Courses such as GGG, where leaving is not visible in activity data, remain a limit of this approach.

**Limitations**: 7 courses, one institution, reduced tuning budget, PPCA approximation, single seed in the main run (notebook 06 repeats A and B with five)."""),
])

nb("06_robustness.ipynb", [
    md("""# 06. Robustness checks: seeds, extra cutoffs, model capacity, time order
The main run used one seed. These checks were added afterwards (representations A and B only; d = 7 and 42 also include C and D). They are produced by `src/s12_extensions.py` and summarised by `src/s13_ext_summary.py`; this notebook only reads the result tables."""),
    code(SETUP),
    md("## 1. Five seeds: B - A on unseen courses. Each cell is the mean over five seeds; `seeds_B_wins` counts the seeds in which B is better."),
    code("""pd.read_csv(RESULTS / "ext_seeds_B_minus_A.csv").round(3)"""),
    md("**Reading**: for logistic regression B is better at every cutoff. For LightGBM and random forest B is better up to d = 28 but worse at d = 56 in every seed, so the benefit depends on the model."),
    md("## 2. Five seeds: mixed - unseen gap"),
    code("""g = pd.read_csv(RESULTS / "ext_seeds_summary.csv")
g.pivot_table(index="d", columns=["rep", "model"], values="gap_mean").round(3)"""),
    md("**Reading**: logistic regression loses almost nothing on a new course; the tree models lose 0.01-0.04 AUC from d = 28. The spread across seeds (column `gap_sd` in the table) is at most 0.011."),
    md("## 3. Does the gap grow with model capacity? (fixed settings, no tuning, seed 42)"),
    code("""pd.read_csv(RESULTS / "ext_regular_summary.csv").round(3)"""),
    md("**Reading**: the smallest or shallowest setting has a smaller gap than the largest or deepest one in all eight comparisons, but the order is not monotone everywhere. One seed and no tuning, so this is descriptive."),
    md("## 4. Past-only training versus leave-one-course-out (identical test rows)"),
    code("""pd.read_csv(RESULTS / "ext_temporal_summary.csv").round(3)"""),
    md("**Reading**: training only on strictly earlier presentations lowers AUC by about 0.005-0.035 in most folds, so the main results are mildly optimistic. The past-only training sets are smaller, so part of the drop is a data-size effect."),
    md("## 5. Negative control: shuffled training labels"),
    code("""r = pd.read_csv(RESULTS / "sanity_shuffled_labels.csv")
print(r.groupby("rep").auc_shuffled.mean().round(3).to_dict())
r.groupby(["rep", "module"]).auc_shuffled.mean().unstack().round(3)"""),
    md("**Reading**: with shuffled labels the per-course AUC is about 0.5 (mean 0.49), as expected when nothing leaks from the held-out rows."),
    md("## 6. Larger tuning budget (LightGBM 25 and RF 12 configurations instead of 4 and 3)"),
    code("""t = pd.read_csv(RESULTS / "ext_tuned_summary.csv")
t[t.d.isin([0, 14, 28, 56])].pivot_table(index=["d", "rep", "model"], columns="budget", values="unseen").round(3)"""),
    md("**Reading**: the larger budget changes unseen-course AUC by at most 0.009 and does not change the pattern, so under-tuning does not explain the main findings."),
    md("## 7. Which features matter around B? (unseen courses, effect on macro AUC relative to B)"),
    code("""a = pd.read_csv(RESULTS / "ext_ablate_summary.csv")
a[a.kind.isin(["drop", "add"])].pivot_table(index=["kind", "variant"], columns=["d", "model"], values="delta_vs_B").round(3)"""),
    md("**Reading**: effects of a single feature are at most 0.014. For logistic regression the most useful B features are `no_assessment_due`, `late_share` and `studied_credits`; adding schedule features from A helps the tree model slightly at d = 56. The union A+B is not better than the better of A and B."),
    md("## 8. Counting courses, not students"),
    code("""c = pd.read_csv(RESULTS / "course_level_tests.csv")
c[c.contrast == "B - A (unseen)"][["d", "model", "offerings_positive", "courses_positive", "mean_diff_course", "course_boot_lo", "course_boot_hi", "signflip_p_courses", "wilcoxon_p_offerings"]].round(3)"""),
    md("**Reading**: for logistic regression at d = 28, B beats A in 15 of 22 offerings but only 4 of 7 courses, and the course-level interval includes 0. The B advantage is suggestive, not established."),
    md("## 9. Compression across seeds (C, PCA k=50, PPCA k=50 minus A, unseen courses)"),
    code("""pd.read_csv(RESULTS / "ext_compress_summary.csv").dropna().round(3)"""),
    md("**Reading**: every compressed representation is below A at every cutoff in every seed. The least negative PPCA - A in any seed is -0.024."),
])
print("notebooks written to", OUT)
