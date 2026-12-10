"""Step 23: explainability summary (the professor asked for an explainable method).

(a) SHAP of a LightGBM (A and B) in the training courses vs the held-out course (computed in s10): do the models rely on the
    same features on a new course?  -> rank correlation and top features.
(b) Standardised logistic-regression coefficients of A and B, one fit per held-out course (day 28): are the weights stable
    across courses?  Stable weights are a mechanistic reason why logistic regression transfers.
outputs: results/explain_shap_rank_stability.csv, results/explain_lr_coefs.csv, results/figures/fig11_explain.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import RESULTS  # noqa: E402
from features import A_COLS, B_COLS  # noqa: E402

pd.set_option("display.width", 200)
# ---------------------------------------------------------------- (a) SHAP rank stability
sh = pd.read_csv(RESULTS / "shap_train_vs_heldout.csv")
rows = []
for (held, rep), g in sh.groupby(["held_out", "rep"]):
    rho = spearmanr(g.shap_train, g.shap_heldout).statistic
    top_tr = g.nlargest(3, "shap_train").feature.tolist()
    top_te = g.nlargest(3, "shap_heldout").feature.tolist()
    rows.append({"held_out": held, "rep": rep, "spearman_train_vs_heldout": rho, "top3_train": ", ".join(top_tr),
                 "top3_heldout": ", ".join(top_te), "top1_same": top_tr[0] == top_te[0]})
st = pd.DataFrame(rows)
st.to_csv(RESULTS / "explain_shap_rank_stability.csv", index=False)
print(st.round(2).to_string(index=False))

# ---------------------------------------------------------------- (b) LR coefficients per held-out course
meta, f, C = ek.load(28)
y = meta.withdrawn.values
out = []
for tr, te, mod in ek.unseen_splits(meta):
    for rep, cols in (("A", A_COLS), ("B", B_COLS)):
        a, _ = ek._fill(f[cols].values[tr].astype(float), f[cols].values[te].astype(float))
        z = StandardScaler().fit_transform(a)
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300).fit(z, y[tr])
        for c, w in zip(cols, lr.coef_[0]):
            out.append({"held_out": mod, "rep": rep, "feature": c, "coef": w})
co = pd.DataFrame(out)
co.to_csv(RESULTS / "explain_lr_coefs.csv", index=False)
sm = co.groupby(["rep", "feature"]).agg(mean=("coef", "mean"), sd=("coef", "std"),
                                         sign_agree=("coef", lambda x: max((x > 0).mean(), (x < 0).mean()))).reset_index()
sm["abs_mean"] = sm["mean"].abs()
print(sm.sort_values(["rep", "abs_mean"], ascending=[True, False]).groupby("rep").head(8).round(3).to_string(index=False))
print("share of features whose coefficient sign is identical in all 7 held-out fits:",
      sm.groupby("rep").sign_agree.apply(lambda x: (x == 1).mean()).round(2).to_dict())

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
g = sh[sh.rep == "A"].groupby("feature")[["shap_train", "shap_heldout"]].mean().sort_values("shap_train", ascending=False).head(8)
y_ = np.arange(len(g))
axs[0].barh(y_ - 0.2, g.shap_train, 0.4, label="training courses", color="#1f77b4")
axs[0].barh(y_ + 0.2, g.shap_heldout, 0.4, label="held-out course", color="#d62728")
axs[0].set_yticks(y_)
axs[0].set_yticklabels(g.index, fontsize=8)
axs[0].invert_yaxis()
axs[0].set_title("LightGBM on A: mean |SHAP|, train vs held-out\n(average of held-out GGG, CCC, EEE)")
axs[0].legend(fontsize=7)
b = co[co.rep == "B"]
order = b.groupby("feature").coef.mean().abs().sort_values(ascending=False).index
for i, ftr in enumerate(order):
    v = b[b.feature == ftr].coef.values
    axs[1].scatter(v, [i] * len(v), s=18, color="#d62728", alpha=0.7)
    axs[1].plot([v.min(), v.max()], [i, i], color="#d62728", lw=0.6)
axs[1].set_yticks(range(len(order)))
axs[1].set_yticklabels(order, fontsize=8)
axs[1].invert_yaxis()
axs[1].axvline(0, color="k", lw=0.6)
axs[1].set_title("Logistic regression on B: standardised coefficient\none dot per held-out course (day 28)")
fig.tight_layout()
fig.savefig(RESULTS / "figures" / "fig11_explain.png", dpi=130)
print("saved fig11")
