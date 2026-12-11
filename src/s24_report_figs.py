"""Step 24: compact figures for the 4-page IEEE report (single-column width, 3.4 in).

fig_r0_pipeline.png    : block diagram of the study design (Okabe-Ito colour-blind-safe palette in all figures)
fig_r1_auc_cutoffs.png : unseen-course AUC by cutoff, A / B / PCA / PPCA / LDA (logistic regression)
fig_r2_pr.png          : precision-recall curves, day 28, unseen courses, logistic regression
fig_r3_pca.png         : AUC against the number of PCA components, with the summary-feature level
fig_r4_coef.png        : logistic-regression coefficients of B in the seven held-out fits
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS  # noqa: E402

OUT = RESULTS.parent / "report"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "font.family": "serif", "axes.linewidth": 0.6})
W, H = 3.4, 2.15

# ---------------------------------------------------------------- r0: pipeline diagram
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(W, 1.5))
ax.set_xlim(0, 3.4); ax.set_ylim(0, 1.5); ax.axis("off")
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.05", fc=fc, ec="#333333", lw=0.6))
    ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="center", fontsize=6.3, fontweight="bold")
    ax.text(x + w / 2, y + (h - 0.2) / 2, body, ha="center", va="center", fontsize=5.2, linespacing=1.15)
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=0.7, color="#333333"))
bw, bh = 1.07, 0.62
xs = (0.0, 1.165, 2.33)
box(xs[0], 0.82, bw, bh, "1 Risk set", "students registered\nby day d, not yet\nwithdrawn", "#E8F1F8")
box(xs[1], 0.82, bw, bh, "2 Features", "records up to day d:\nA summary, B relative\nC clicks, D compressed", "#E8F1F8")
box(xs[2], 0.82, bw, bh, "3 Models", "LR, RF, LightGBM,\ntuned on training\nrows only", "#E8F1F8")
box(xs[2], 0.06, bw, bh, "4 Evaluate", "mixed: 5-fold CV\nunseen: train on 6,\ntest on the 7th", "#FBEBD9")
box(xs[1], 0.06, bw, bh, "5 Gap", "mixed minus unseen\nper-course mean AUC", "#FBEBD9")
box(xs[0], 0.06, bw, bh, "6 Report", "bootstrap, course tests"+"\nPR, F1, errors, SHAP,\nleakage audit", "#FBEBD9")
arrow(xs[0] + bw, 1.13, xs[1], 1.13); arrow(xs[1] + bw, 1.13, xs[2], 1.13)
arrow(xs[2] + bw / 2, 0.82, xs[2] + bw / 2, 0.68)
arrow(xs[2], 0.37, xs[1] + bw, 0.37); arrow(xs[1], 0.37, xs[0] + bw, 0.37)
fig.savefig(OUT / "fig_r0_pipeline.png", dpi=250)
plt.close(fig)

# ---------------------------------------------------------------- r1: AUC by cutoff
seeds = pd.read_csv(RESULTS / "ext_seeds_summary.csv")
lda = pd.read_csv(RESULTS / "ext_lda_summary.csv")
macro = pd.read_csv(RESULTS / "macro_metrics.csv")
fig, ax = plt.subplots(figsize=(W, H))
for rep, lab, c, ls in (("A", "A summary (20)", "#0072B2", "-"), ("B", "B course-relative (12)", "#D55E00", "-")):
    s = seeds[(seeds.rep == rep) & (seeds.model == "LR")].sort_values("d")
    ax.errorbar(s.d, s.unseen_mean, yerr=s.unseen_sd, color=c, marker="o", ms=3, lw=1.2, label=lab, capsize=1.5, ls=ls)
for rep, lab, c in (("D_pca_k50", "D PCA k=50", "#7f7f7f"), ("D_ppca_k50", "D PPCA k=50", "#009E73")):
    s = macro[(macro.rep == rep) & (macro.model == "LR") & (macro.setting == "unseen")].sort_values("d")
    ax.plot(s.d, s.roc_auc, color=c, marker="s", ms=2.5, lw=1, label=lab)
s = lda[(lda.rep == "D_lda") & (lda.model == "LR") & (lda.setting == "unseen")].sort_values("d")
ax.plot(s.d, s.macro_auc, color="#E69F00", marker="^", ms=2.5, lw=1, ls="--", label="D LDA (1 comp.)")
ax.axhline(0.5, color="k", lw=0.5, ls=":")
ax.set_xlabel("cutoff day d")
ax.set_ylabel("per-course mean AUC, unseen")
ax.set_xticks([0, 7, 14, 28, 42, 56])
ax.set_ylim(0.50, 0.70)
ax.legend(ncol=2, loc="upper left", frameon=False)
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig_r1_auc_cutoffs.png", dpi=250)

# ---------------------------------------------------------------- r2: PR curves
runs = pd.read_parquet(CACHE / "all_runs.parquet", columns=["d", "setting", "rep", "model", "module", "y", "p_cal"])
runs = runs[(runs.d == 28) & (runs.setting == "unseen") & (runs.model == "LR") & runs.rep.isin(["A", "B", "C", "D_ppca_k50"])]
fig, ax = plt.subplots(figsize=(W, H))
for rep, lab, c in (("A", "A", "#0072B2"), ("B", "B", "#D55E00"), ("C", "C click matrix", "#7f7f7f"), ("D_ppca_k50", "D PPCA", "#009E73")):
    g = runs[runs.rep == rep]
    pr, rc, _ = precision_recall_curve(g.y, g.p_cal)
    ax.plot(rc, pr, color=c, lw=1.1, label=f"{lab} (AP {average_precision_score(g.y, g.p_cal):.3f})")
prev = runs[runs.rep == "A"].y.mean()
ax.axhline(prev, color="k", ls=":", lw=0.7, label=f"no skill ({prev:.3f})")
ax.set_xlabel("recall")
ax.set_ylabel("precision")
ax.set_ylim(0, 0.8)
ax.legend(frameon=False)
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig_r2_pr.png", dpi=250)

# ---------------------------------------------------------------- r3: PCA diagnosis
pdg = pd.read_csv(RESULTS / "pca_diagnosis.csv")
fig, ax = plt.subplots(figsize=(W, H))
for d, c in ((28, "#0072B2"), (56, "#D55E00")):
    s = pdg[(pdg.d == d) & pdg.variant.str.startswith("PCA k=")].copy()
    s["k"] = s.variant.str.extract(r"k=(\d+)").astype(int)
    s = s.sort_values("k")
    ax.plot(s.k, s.macro_auc, marker="o", ms=3, color=c, lw=1.2, label=f"PCA of click matrix, d={d}")
    a = pdg[(pdg.d == d) & (pdg.variant == "A raw (20)")].macro_auc.iloc[0]
    ax.axhline(a, color=c, ls=":", lw=1, label=f"summary A, d={d}")
    r = pdg[(pdg.d == d) & (pdg.variant == "C raw (all columns)")].macro_auc.iloc[0]
    ax.scatter([300], [r], color=c, marker="x", s=14, zorder=3)
ax.text(300, 0.538, "raw C", ha="center", fontsize=5.5)
ax.set_xscale("log")
ax.set_xlabel("number of PCA components k")
ax.set_ylabel("per-course mean AUC, unseen")
ax.set_ylim(0.49, 0.65)
ax.legend(frameon=False, loc="lower left", fontsize=5.8)
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig_r3_pca.png", dpi=250)

# ---------------------------------------------------------------- r4: LR coefficients
co = pd.read_csv(RESULTS / "explain_lr_coefs.csv")
b = co[co.rep == "B"]
order = b.groupby("feature").coef.mean().abs().sort_values(ascending=False).index[:8]
fig, ax = plt.subplots(figsize=(W, H))
for i, ftr in enumerate(order):
    v = b[b.feature == ftr].coef.values
    ax.plot([v.min(), v.max()], [i, i], color="#D55E00", lw=0.8)
    ax.scatter(v, [i] * len(v), s=7, color="#D55E00", zorder=3)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=6)
ax.invert_yaxis()
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("standardised coefficient (dot = held-out course)")
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig_r4_coef.png", dpi=250)
# ---------------------------------------------------------------- r5: SHAP train vs held-out (LightGBM on A)
sh = pd.read_csv(RESULTS / "shap_train_vs_heldout.csv")
g = sh[sh.rep == "A"].groupby("feature")[["shap_train", "shap_heldout"]].mean().sort_values("shap_train", ascending=False).head(7)
fig, ax = plt.subplots(figsize=(W, H))
y_ = np.arange(len(g))
ax.barh(y_ - 0.2, g.shap_train, 0.4, label="training courses", color="#0072B2")
ax.barh(y_ + 0.2, g.shap_heldout, 0.4, label="held-out course", color="#D55E00")
ax.set_yticks(y_)
ax.set_yticklabels(g.index, fontsize=6)
ax.invert_yaxis()
ax.set_xlabel("mean |SHAP| (LightGBM on A, day 28)")
ax.legend(frameon=False, loc="center right")
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig_r5_shap.png", dpi=250)
print("figures saved to", OUT)
