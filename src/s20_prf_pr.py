"""Step 20: precision / recall / F1 per course (macro) and precision-recall curves.

Reads the saved predictions of the main run (cache/all_runs.parquet). The decision threshold of every fold is the one chosen
on the TRAINING rows only (maximum F1 of the calibrated out-of-fold scores), so nothing is tuned on the test course.

outputs: results/metrics_prf_macro.csv, results/figures/fig9_pr_curves.png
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

REPS = ["A", "B", "C", "D_pca_k50", "D_ppca_k50", "prior"]
cols = ["d", "setting", "fold", "rep", "model", "module", "y", "p_cal", "thr"]
runs = pd.read_parquet(CACHE / "all_runs.parquet", columns=cols)
runs = runs[runs.rep.isin(REPS)].copy()
runs["pred"] = runs.p_cal.values >= runs.thr.values
runs["tp"] = runs.pred & (runs.y == 1)
print("rows", len(runs), flush=True)

rows = []
for (d, setting, rep, model, mod), g in runs.groupby(["d", "setting", "rep", "model", "module"], observed=True):
    y = g.y.values
    prev = y.mean()
    npred = g.pred.sum()
    prec = g.tp.sum() / max(npred, 1)
    rec = g.tp.sum() / max((y == 1).sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    tn = ((~g.pred.values) & (y == 0)).sum()
    fp = (g.pred.values & (y == 0)).sum()
    fn = ((~g.pred.values) & (y == 1)).sum()
    tp_ = g.tp.sum()
    acc = (tp_ + tn) / len(y)
    spec = tn / max(tn + fp, 1)
    bal = 0.5 * (rec + spec)
    den = np.sqrt(float(tp_ + fp) * (tp_ + fn) * (tn + fp) * (tn + fn))
    mcc = (tp_ * tn - fp * fn) / den if den > 0 else 0.0
    k = max(int(round(0.2 * len(y))), 1)  # flag the 20% highest-risk students: threshold-free comparison at equal workload
    top = np.argsort(-g.p_cal.values, kind="stable")[:k]
    p20 = y[top].mean()
    r20 = y[top].sum() / max((y == 1).sum(), 1)
    rows.append({"d": d, "setting": setting, "rep": rep, "model": model, "module": mod, "prevalence": prev,
                 "precision_top20": p20, "recall_top20": r20, "accuracy": acc, "balanced_accuracy": bal, "mcc": mcc,
                 "precision": prec, "recall": rec, "f1": f1, "flag_rate": npred / len(y),
                 "pr_auc": average_precision_score(y, g.p_cal.values),
                 "f1_flag_everyone": 2 * prev / (1 + prev)})
per = pd.DataFrame(rows)
per.to_csv(RESULTS / "metrics_prf_per_course.csv", index=False)
mac = per.groupby(["d", "setting", "rep", "model"]).agg(
    macro_precision=("precision", "mean"), macro_recall=("recall", "mean"), macro_f1=("f1", "mean"),
    macro_pr_auc=("pr_auc", "mean"), macro_prevalence=("prevalence", "mean"),
    macro_f1_flag_everyone=("f1_flag_everyone", "mean"), macro_flag_rate=("flag_rate", "mean"),
    macro_precision_top20=("precision_top20", "mean"), macro_recall_top20=("recall_top20", "mean"),
    macro_accuracy=("accuracy", "mean"), macro_balanced_accuracy=("balanced_accuracy", "mean"), macro_mcc=("mcc", "mean")).reset_index()
mac["precision_lift"] = mac.macro_precision / mac.macro_prevalence
mac.to_csv(RESULTS / "metrics_prf_macro.csv", index=False)
pd.set_option("display.width", 220)
print(mac[(mac.d.isin([28, 56])) & (mac.setting == "unseen") & mac.model.isin(["LR", "LGBM", "RF", "prior"])
          & mac.rep.isin(["A", "B", "prior"])].round(3).to_string(index=False))

# ------------------------------------------------------------------ figure: PR curves, day 28, unseen courses, logistic regression
sub = runs[(runs.d == 28) & (runs.setting == "unseen") & (runs.model == "LR")]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
for rep, lab, c in (("A", "A summary", "#1f77b4"), ("B", "B course-relative", "#d62728"), ("C", "C click matrix", "#7f7f7f"),
                    ("D_ppca_k50", "D PPCA k=50", "#2ca02c")):
    g = sub[sub.rep == rep]
    pr, rc, _ = precision_recall_curve(g.y, g.p_cal)
    ax.plot(rc, pr, color=c, label=f"{lab} (AP {average_precision_score(g.y, g.p_cal):.3f})")
base = sub[sub.rep == "A"].y.mean()
ax.axhline(base, color="k", ls=":", lw=0.8, label=f"no-skill = prevalence {base:.3f}")
ax.set_xlabel("recall")
ax.set_ylabel("precision")
ax.set_title("Day 28, unseen courses, logistic regression\n(all 7 held-out courses pooled)")
ax.legend(fontsize=7)
ax = axs[1]
g = sub[sub.rep == "B"]
cm = dict(zip(sorted(g.module.unique()), plt.cm.tab10(np.arange(7))))
for mod, gg in g.groupby("module"):
    pr, rc, _ = precision_recall_curve(gg.y, gg.p_cal)
    ax.plot(rc, pr, color=cm[mod], label=mod)
    ax.axhline(gg.y.mean(), color=cm[mod], ls=":", lw=0.7)
ax.set_xlabel("recall")
ax.set_title("B course-relative, one curve per held-out course\n(dotted = that course's prevalence)")
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(RESULTS / "figures" / "fig9_pr_curves.png", dpi=130)
print("saved fig9")
