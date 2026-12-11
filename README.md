# Unseen-course withdrawal prediction on OULAD (CSC 586 final project)

Question: which feature representation (summary, course-relative, click matrix, PCA/PPCA-compressed) lets an
early-warning model for withdrawal transfer to a course it has never seen?

## Data and attribution
The Open University Learning Analytics Dataset (OULAD; Kuzilek, Hlosta & Zdrahal, 2017, Scientific Data 4:170171) is released under CC BY 4.0
and is **not** included in this repository. Download it from https://archive.ics.uci.edu/dataset/349 and unpack it into
`open+university+learning+analytics+dataset/` next to `src/`. The baseline and replication follow Lim (2026), *Student-Disjoint Cross-Module
Benchmarking for Calibrated Early Warning in Online Learning*, IJACSA 17(9). Install the Python packages with `pip install -r requirements.txt`.
Generated caches (`cache/`) are rebuilt by `s01_setup.py` and `s03_features.py`.

## Layout
| Path | What it is |
| --- | --- |
| `src/common.py` | paths, loaders, **risk-set definition** (registered <= d, unregistered > d) |
| `src/features.py` | feature construction for a cutoff day d (A summary, B course-relative, C click matrix) |
| `src/ppca.py` | probabilistic PCA by EM with structurally missing columns |
| `src/evalkit.py` | splits (mixed / unseen course), representations (PCA, PPCA fitted on train only), tuning, Platt calibration, metrics |
| `src/s01_setup.py` ... `s23_explain_summary.py` | numbered pipeline steps (see below) |
| `notebook/01..05_*.ipynb` | readable walk-through; they read cached data and saved results only |
| `tests/test_core.py` | 15 tests: counts, risk set, no feature leakage, split disjointness, PPCA recovery |
| `results/`, `results/figures/` | result tables and figures |
| `cache/` | generated data (not committed): daily clicks, features, per-job predictions |

## Run order
```
.venv\Scripts\python.exe src\s01_setup.py            # integrity checks + cache the 454 MB click log
.venv\Scripts\python.exe src\s02_eda.py
.venv\Scripts\python.exe src\s03_features.py 0 14 28 56
.venv\Scripts\python.exe src\s03_features.py 7 42      # extra cutoffs
.venv\Scripts\python.exe src\s05_replicate.py        # Lim (2026) replication, day 28
.venv\Scripts\python.exe -u src\s04_run.py 56 28 14 0 --workers 30   # 48 jobs, several hours; keep the PC awake
.venv\Scripts\python.exe -u src\s04_run.py 42 7 --workers 28           # full pipeline at the extra cutoffs
.venv\Scripts\python.exe src\s06_summarize.py
.venv\Scripts\python.exe src\s07_ablation.py
.venv\Scripts\python.exe src\s08_macro.py            # per-course (macro) metrics + student-cluster bootstrap
.venv\Scripts\python.exe src\s09_figures.py
.venv\Scripts\python.exe src\s10_explain.py          # t-SNE, SHAP, course traits
.venv\Scripts\python.exe src\s11_error_analysis.py
# robustness extensions (results/EXTENSIONS.md)
.venv\Scripts\python.exe src\s12_extensions.py seeds --workers 30      # 4 extra seeds for A/B, d = 0,7,14,28,42,56
.venv\Scripts\python.exe src\s12_extensions.py regular --workers 24    # fixed-capacity sweep
.venv\Scripts\python.exe src\s12_extensions.py temporal --workers 24   # past-only training
.venv\Scripts\python.exe src\s12_extensions.py compress --workers 30   # C, PCA, PPCA over seeds at d = 14,28,56
.venv\Scripts\python.exe src\s12_extensions.py lda --workers 30        # one-component LDA reference
.venv\Scripts\python.exe src\s13_ext_summary.py                        # ext_*.csv, fig8
.venv\Scripts\python.exe src\s14_sanity.py                             # negative control: shuffled training labels
.venv\Scripts\python.exe src\s15_more_tuning.py ablate                 # drop-one / add-one features around B
.venv\Scripts\python.exe src\s15_more_tuning.py tuned --workers 30     # larger tuning budget, A / B / A+B
.venv\Scripts\python.exe src\s16_course_level.py                       # tests counting offerings and courses
.venv\Scripts\python.exe src\s17_ablate_summary.py
.venv\Scripts\python.exe src\s18_tuned_summary.py
.venv\Scripts\python.exe src\s19_lda_summary.py
.venv\Scripts\python.exe src\s20_prf_pr.py            # precision / recall / F1, PR curves (fig9)
.venv\Scripts\python.exe src\s21_pca_diagnosis.py     # why PCA/PPCA underperform (fig10)
.venv\Scripts\python.exe src\s22_reg_tuning.py         # regularised tuning of tree models (~5 min on 24 workers)
.venv\Scripts\python.exe src\s23_explain_summary.py    # SHAP rank stability, LR coefficient stability (fig11)
.venv\Scripts\python.exe src\s24_report_figs.py       # figures for the 4-page report (report/)
.venv\Scripts\python.exe src\s25_build_report.py       # report/report.html -> report/Lee_SungHyun_Project.pdf (needs Edge, pymupdf)
.venv\Scripts\python.exe src\s26_new_hypotheses.py     # training-course curve, B feature blocks, subgroup audit
.venv\Scripts\python.exe src\s27_cold_start_b.py       # B with reference distribution from few / no test-course students
.venv\Scripts\python.exe src\s28_literature_ideas.py   # course meta-features, few-shot adaptation
.venv\Scripts\python.exe src\s29_new_methods.py        # B+, CORAL, invariant features, ensembles, trend, demographics, short horizon
# supplementary datasets (not in the repository): Zenodo record 5913337 -> KDDCup15.rar, XuetangX.rar, extract each to its own folder
.venv\Scripts\python.exe src\s30_kdd_replication.py <KDDCup15 folder>       # KDD Cup 2015, 39 courses (untuned, 1 seed)
.venv\Scripts\python.exe src\s31_xuetangx_replication.py <XuetangX folder>  # XuetangX, 19 courses (untuned, 1 seed)
.venv\Scripts\python.exe tools\build_notebooks.py    # regenerate notebooks, then execute them with nbconvert
.venv\Scripts\python.exe -m pytest tests -q
```

Slides: `slides/Lee_SungHyun_Slides.pptx` (PDF copy alongside).

## Settings actually used
- Cutoffs d = 0, 14, 28, 56 in the main run (7 and 42 added later). Seed 42 (extensions repeat A and B with five seeds). Target = withdraws after day d. Scores and demographics are not features.
- Mixed: stratified 5-fold grouped by student. Unseen: leave one course out, test-course students removed from training.
- Tuning inside training rows only (random search: LR 4, LightGBM 4, RF 3 configs; 3 inner folds; PR-AUC). RF only on A and B.
- Platt calibration fitted on out-of-fold training predictions.
- PCA: fixed k = 10/20/50/100 and 90/95/99% variance. PPCA: fixed k only (fitted once at k=100 and truncated).
- Primary metric: mean over held-out courses of per-course AUC (pooled AUC is inflated by between-course base-rate differences).

## Robustness extensions (results/EXTENSIONS.md)
Five seeds (A and B only, LR/LightGBM/RF), extra cutoffs d = 7 and 42, a fixed-capacity sweep, and a past-only
(time-ordered) training variant. The extensions use only representations A and B, so the compression results
(C, D) still come from the single-seed main run at d = 0, 14, 28, 56.

## Known limitations
7 courses from one institution; reduced tuning budget; main run uses one seed (extensions repeat A/B with five); compression (C, D) is repeated with four seeds only at d = 14, 28, 56 (LR and LightGBM); PPCA truncation is an approximation; the Lim (2026)
replication matches the mixed AUROC but not exactly the unseen AUROC or the PR-AUC finding.

## Use of AI tools
I used an AI assistant (Anthropic's Claude) for parts of the coding, debugging, experiment runs, and the drafting and editing of the report; the AI did not do all of the work. I defined the research questions, the evaluation design and what to test, reviewed the code and results, decided what to report, and checked the reported numbers against the output files.
