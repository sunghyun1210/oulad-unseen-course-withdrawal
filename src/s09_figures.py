"""Step 6: figures for the report."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS  # noqa: E402

FIG = RESULTS / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
mac = pd.read_csv(RESULTS / "macro_metrics.csv")
gap = pd.read_csv(RESULTS / "macro_gap.csv")
pooled = pd.read_csv(RESULTS / "pooled_metrics.csv")
bm = pd.read_csv(RESULTS / "by_module_metrics.csv")
COL = {"A": "#1f77b4", "B": "#d62728", "C": "#7f7f7f", "pca": "#2ca02c", "ppca": "#ff7f0e"}

# 1. macro unseen AUC by representation (best of LR / LGBM) at each cutoff -------------------
reps = ["reg_only", "clicks_only", "A", "B", "C", "D_pca_k50", "D_ppca_k50"]
fig, axs = plt.subplots(1, 6, figsize=(18, 3.2), sharey=True)
for ax, d in zip(axs, (0, 7, 14, 28, 42, 56)):
    u = mac[(mac.d == d) & (mac.setting == "unseen") & mac.rep.isin(reps)]
    best = u.groupby("rep").roc_auc.max().reindex(reps)
    ax.bar(range(len(reps)), best.values, color=[COL.get(r.split("_")[0] if r.startswith("D") else r, "#aaa") for r in reps])
    for i, v in enumerate(best.values):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(reps)))
    ax.set_xticklabels(reps, rotation=60, ha="right")
    ax.set_title(f"d = {d}")
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
axs[0].set_ylabel("per-course mean AUC, unseen course")
axs[0].set_ylim(0.45, 0.70)
fig.tight_layout()
fig.savefig(FIG / "fig1_macro_auc_by_rep.png")

# 2. mixed vs unseen per-course AUC (gap) ---------------------------------------------------
fig, ax = plt.subplots(figsize=(5.5, 3.5))
for r, c in (("A", COL["A"]), ("B", COL["B"]), ("D_ppca_k50", COL["ppca"]), ("D_pca_k50", COL["pca"])):
    g = gap[(gap.rep == r) & (gap.model == "LR")].sort_values("d")
    ax.plot(g.d, g.macro_auc_mixed, "-o", color=c, label=f"{r} mixed")
    ax.plot(g.d, g.macro_auc_unseen, "--s", color=c, label=f"{r} unseen")
ax.set_xlabel("cutoff d (days)")
ax.set_ylabel("per-course mean AUC (LR)")
ax.legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "fig2_mixed_vs_unseen.png")

# 3. performance vs number of features, d = 28 and 56 ---------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, d in zip(axs, (28, 56)):
    p = pooled[(pooled.d == d) & (pooled.setting == "unseen")][["rep", "model", "n_features"]].drop_duplicates()
    m = mac[(mac.d == d) & (mac.setting == "unseen")].merge(p, on=["rep", "model"])
    m = m[m.model == "LGBM"]
    for lab, sel, c, mk in (("PCA fixed k", m.rep.str.startswith("D_pca_k"), COL["pca"], "o"),
                            ("PPCA fixed k", m.rep.str.startswith("D_ppca_k"), COL["ppca"], "s"),
                            ("PCA 90/95/99% var", m.rep.str.startswith("D_pca_v"), COL["pca"], "^"),
                            ("click matrix C", m.rep == "C", COL["C"], "D"),
                            ("summary A", m.rep == "A", COL["A"], "*"), ("course-relative B", m.rep == "B", COL["B"], "*")):
        s = m[sel].sort_values("n_features")
        ax.plot(s.n_features, s.roc_auc, marker=mk, color=c, ls="-" if len(s) > 1 else "none", label=lab, ms=7)
    ax.set_xscale("log")
    ax.set_xlabel("number of features")
    ax.set_title(f"LightGBM, unseen course, d = {d}")
axs[0].set_ylabel("per-course mean AUC")
axs[0].legend(fontsize=6)
fig.tight_layout()
fig.savefig(FIG / "fig3_perf_vs_features.png")

# 4. per-course unseen AUC heatmap (LR), d = 28 ---------------------------------------------
h = bm[(bm.d == 28) & (bm.setting == "unseen") & (bm.model == "LR") & bm.rep.isin(reps)].pivot(index="rep", columns="module", values="roc_auc").reindex(reps)
fig, ax = plt.subplots(figsize=(6, 3.2))
im = ax.imshow(h.values, cmap="RdYlGn", vmin=0.45, vmax=0.70, aspect="auto")
ax.set_xticks(range(7))
ax.set_xticklabels(h.columns)
ax.set_yticks(range(len(h)))
ax.set_yticklabels(h.index)
for i in range(h.shape[0]):
    for j in range(h.shape[1]):
        ax.text(j, i, f"{h.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="AUC")
ax.set_title("Held-out course AUC, LR, d = 28")
fig.tight_layout()
fig.savefig(FIG / "fig4_course_heatmap.png")

# 5. reliability curves per held-out course, d = 28, LR, A vs B (raw and Platt) --------------
runs = pd.read_parquet(CACHE / "all_runs.parquet", columns=["d", "setting", "rep", "model", "module", "y", "p_cal"])
fig, axs = plt.subplots(2, 4, figsize=(12, 5.5), sharex=True, sharey=True)
for ax, mod in zip(axs.ravel(), sorted(runs.module.unique())):
    for r, c in (("A", COL["A"]), ("B", COL["B"])):
        s = runs[(runs.d == 28) & (runs.setting == "unseen") & (runs.rep == r) & (runs.model == "LR") & (runs.module == mod)]
        q = pd.qcut(s.p_cal, 8, duplicates="drop")
        t = s.groupby(q, observed=True).agg(p=("p_cal", "mean"), y=("y", "mean"))
        ax.plot(t.p, t.y, "-o", color=c, ms=3, label=r)
    ax.plot([0, 0.6], [0, 0.6], "k:", lw=0.7)
    ax.set_title(mod)
axs.ravel()[-1].axis("off")
axs[0, 0].legend(fontsize=7)
fig.supxlabel("predicted probability (Platt-calibrated)")
fig.supylabel("observed withdrawal rate")
fig.tight_layout()
fig.savefig(FIG / "fig5_reliability.png")
print("figures written:", sorted(p.name for p in FIG.glob("*.png")))
