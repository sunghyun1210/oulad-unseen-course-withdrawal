"""Step 7: t-SNE by course, SHAP (training courses vs held-out course), course-trait correlations."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "8"
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import RESULTS, SEED  # noqa: E402
from features import A_COLS, B_COLS  # noqa: E402
from ppca import PPCA  # noqa: E402

FIG = RESULTS / "figures"
d = 28
meta, f, C = ek.load(d)
rng = np.random.default_rng(SEED)
sub = np.sort(rng.choice(len(meta), 7000, replace=False))
mods = np.asarray(meta.code_module.astype(str).values, dtype=object)
COLORS = dict(zip(sorted(set(mods)), plt.cm.tab10(np.arange(7))))

# ---- t-SNE: do courses separate? (descriptive only: transforms fit on all rows) -------------
Cz = np.nan_to_num(C)
pp = PPCA(50, n_iter=20, seed=SEED).fit(C, mods)
spaces = {
    "A summary": StandardScaler().fit_transform(np.nan_to_num(f[A_COLS].values.astype(float))[sub]),
    "B course-relative": StandardScaler().fit_transform(np.nan_to_num(f[B_COLS].values.astype(float))[sub]),
    "D PCA (k=50)": PCA(50, random_state=SEED).fit_transform(Cz)[sub],
    "D PPCA (k=50)": pp.transform(C, mods)[sub],
}
fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
sep = {}
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
for ax, (name, X) in zip(axs, spaces.items()):
    emb = TSNE(2, perplexity=40, init="pca", random_state=SEED).fit_transform(X)
    for m in sorted(COLORS):
        k = mods[sub] == m
        ax.scatter(emb[k, 0], emb[k, 1], s=2, color=COLORS[m], label=m, alpha=0.6)
    ax.set_title(name)
    ax.set_xticks([]); ax.set_yticks([])
    # how well can the course be read off the representation? (5-fold kNN accuracy; chance ~ largest-class share)
    sep[name] = cross_val_score(KNeighborsClassifier(15), X, mods[sub], cv=5).mean()
axs[0].legend(markerscale=5, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig6_tsne_by_course.png")
pd.Series(sep, name="knn_course_accuracy").to_csv(RESULTS / "tsne_course_separability.csv")
print("course separability (kNN accuracy, chance=%.2f):" % pd.Series(mods[sub]).value_counts(normalize=True).max(), sep)

# ---- SHAP: A and B, LGBM trained on 6 courses, explained on training courses vs held-out -----
rows = []
for held in ("GGG", "CCC", "EEE"):
    tr, te, _ = [s for s in ek.unseen_splits(meta) if s[2] == held][0]
    for rep, cols in (("A", A_COLS), ("B", B_COLS)):
        X = f[cols].values.astype(float)
        a, b = ek._fill(X[tr], X[te])
        y = meta.withdrawn.values
        m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, colsample_bytree=0.8,
                           subsample=0.8, subsample_freq=1, scale_pos_weight=(y[tr] == 0).sum() / (y[tr] == 1).sum(),
                           verbose=-1, random_state=SEED, n_jobs=8).fit(a, y[tr])
        ex = shap.TreeExplainer(m)
        s_tr = np.abs(ex.shap_values(a[rng.choice(len(a), 3000, replace=False)])).mean(0)
        s_te = np.abs(ex.shap_values(b[rng.choice(len(b), min(3000, len(b)), replace=False)])).mean(0)
        for c, u, v in zip(cols, s_tr, s_te):
            rows.append({"held_out": held, "rep": rep, "feature": c, "shap_train": u, "shap_heldout": v})
sh = pd.DataFrame(rows)
sh.to_csv(RESULTS / "shap_train_vs_heldout.csv", index=False)
for (held, rep), g in sh.groupby(["held_out", "rep"]):
    g = g.assign(rank_train=g.shap_train.rank(ascending=False), rank_held=g.shap_heldout.rank(ascending=False))
    rho = g.rank_train.corr(g.rank_held)
    print(f"{held} {rep}: rank correlation of feature importance (train vs held-out) = {rho:.2f}; top-3 train:",
          list(g.nlargest(3, 'shap_train').feature), "top-3 held-out:", list(g.nlargest(3, 'shap_heldout').feature))

# ---- course traits vs the benefit of course-relative features ------------------------------
bm = pd.read_csv(RESULTS / "by_module_metrics.csv")
enr = pd.read_parquet(ek.CACHE / "enrollments.parquet")
asm = pd.read_parquet(ek.CACHE / "assessments.parquet")
first_due = asm[asm.assessment_type != "Exam"].groupby("code_module").date.min()
vle = pd.read_csv(ek.CACHE.parent / "open+university+learning+analytics+dataset" / "vle.csv", na_values=["?"])
ntypes = vle.groupby("code_module").activity_type.nunique()
rate = enr.groupby("code_module").withdrawn.mean()
tr = []
for dd in (14, 28, 56):
    g = bm[(bm.d == dd) & (bm.setting == "unseen") & (bm.model == "LR")].pivot(index="module", columns="rep", values="roc_auc")
    t = pd.DataFrame({"d": dd, "auc_A": g["A"], "auc_B": g["B"], "B_minus_A": g["B"] - g["A"],
                      "first_due_day": first_due, "n_activity_types": ntypes, "withdraw_rate": rate})
    tr.append(t.reset_index())
tr = pd.concat(tr)
tr.to_csv(RESULTS / "course_traits.csv", index=False)
print(tr[tr.d == 28].round(3).to_string(index=False))
for dd in (14, 28, 56):
    t = tr[tr.d == dd]
    print(dd, {c: round(t.B_minus_A.corr(t[c], method="spearman"), 2) for c in ("first_due_day", "n_activity_types", "withdraw_rate")})
