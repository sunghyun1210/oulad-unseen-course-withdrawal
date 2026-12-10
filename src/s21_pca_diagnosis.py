"""Step 21: why do PCA / PPCA / LDA underperform the summary features?  (day 28 and 56, unseen courses)

Tests four explanations, each with logistic regression (tuned inside the training courses as in the main run):
  H1 compression loses the information in the click matrix       -> raw C vs PCA k=50 vs PCA with all components
  H2 compression is harmful in itself ("too few features")       -> PCA applied to the dense summary set A (20 -> 10) vs A
  H3 variance is not relevance: the top components describe how much / where students click, not who leaves
       -> per-component: share of variance, share explained by course identity (eta^2), within-course AUC against withdrawal
  H4 a supervised choice of columns beats variance-ordered components -> top-50 columns by training AUC vs PCA k=50
  also: AUC against the number of components k = 1 ... 100

usage: python s21_pca_diagnosis.py [--workers N]
outputs: results/pca_diagnosis.csv, results/pca_components.csv, results/figures/fig10_pca_diagnosis.png
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import sys
import traceback

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import CACHE, RESULTS  # noqa: E402
from features import A_COLS  # noqa: E402

KS = [1, 2, 5, 10, 20, 50, 100, 200]


def col_auc(X, y):
    """Univariate AUC of every column (rank based), 0.5 = no signal."""
    from scipy.stats import rankdata

    r = np.apply_along_axis(rankdata, 0, X)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def job(d, fold_i):
    meta, f, C = ek.load(d)
    tr, te, mod = ek.unseen_splits(meta)[fold_i]
    y = meta.withdrawn.values
    inner = {"module": meta.code_module.values[tr], "student": meta.id_student.values[tr]}
    Ctr, Cte = np.nan_to_num(C[tr]), np.nan_to_num(C[te])
    pca = PCA(n_components=min(300, Ctr.shape[1] - 1), svd_solver="randomized", random_state=42).fit(Ctr)
    ptr, pte = pca.transform(Ctr), pca.transform(Cte)
    rows = []

    def run(name, Xtr, Xte, **extra):
        p, *_ = ek.tune_fit_predict("LR", Xtr, y[tr], inner, Xte, "unseen")
        rows.append({"d": d, "module": mod, "variant": name, "auc": roc_auc_score(y[te], p), "n_features": Xtr.shape[1], **extra})

    # H1 / curve
    run("C raw (all columns)", Ctr, Cte)
    for k in KS:
        if k <= ptr.shape[1]:
            run(f"PCA k={k}", ptr[:, :k], pte[:, :k], k=k)
    # H2: PCA on the dense summary features
    Xa_tr, Xa_te = ek._fill(f[A_COLS].values[tr].astype(float), f[A_COLS].values[te].astype(float))
    run("A raw (20)", Xa_tr, Xa_te)
    mu, sd = Xa_tr.mean(0), Xa_tr.std(0) + 1e-9
    pa = PCA(10, random_state=42).fit((Xa_tr - mu) / sd)
    run("A -> PCA k=10", pa.transform((Xa_tr - mu) / sd), pa.transform((Xa_te - mu) / sd))
    pa5 = PCA(5, random_state=42).fit((Xa_tr - mu) / sd)
    run("A -> PCA k=5", pa5.transform((Xa_tr - mu) / sd), pa5.transform((Xa_te - mu) / sd))
    # H4: supervised column choice vs variance-ordered components
    auc_tr = np.abs(col_auc(Ctr, y[tr]) - 0.5)
    top = np.argsort(-auc_tr)[:50]
    run("C top-50 columns by training AUC", Ctr[:, top], Cte[:, top])
    # H3: per-component diagnostics (training rows of this fold for variance / eta; test course for withdrawal AUC)
    comp = []
    mods_tr = meta.code_module.values[tr]
    tot = ptr.var(0)
    for j in range(20):
        z = ptr[:, j]
        gm = z.mean()
        between = sum((mods_tr == m).sum() * (z[mods_tr == m].mean() - gm) ** 2 for m in np.unique(mods_tr)) / (len(z) * z.var())
        a_tr = roc_auc_score(y[tr], z)
        a_te = roc_auc_score(y[te], pte[:, j])
        comp.append({"d": d, "module": mod, "component": j + 1, "var_share": pca.explained_variance_ratio_[j],
                     "course_eta2": between, "auc_train": a_tr, "auc_heldout_sign_from_train": a_te if a_tr >= 0.5 else 1 - a_te})
    return rows, comp


if __name__ == "__main__":
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 14

    def safe(*a):
        try:
            return job(*a)
        except Exception:
            print("FAILED", a, traceback.format_exc()[-600:], flush=True)
            return [], []

    out = Parallel(n_jobs=workers)(delayed(safe)(d, i) for d in (28, 56) for i in range(7))
    R = pd.DataFrame([r for rr, _ in out for r in rr])
    Cc = pd.DataFrame([r for _, cc in out for r in cc])
    R.to_csv(RESULTS / "pca_diagnosis_per_course.csv", index=False)
    S = R.groupby(["d", "variant"]).agg(macro_auc=("auc", "mean"), n_features=("n_features", "mean")).reset_index()
    S.to_csv(RESULTS / "pca_diagnosis.csv", index=False)
    Cs = Cc.groupby(["d", "component"]).agg(var_share=("var_share", "mean"), course_eta2=("course_eta2", "mean"),
                                           auc_train=("auc_train", "mean"), auc_heldout=("auc_heldout_sign_from_train", "mean")).reset_index()
    Cs.to_csv(RESULTS / "pca_components.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.round(3).to_string(index=False))
    print(Cs[Cs.component <= 10].round(3).to_string(index=False))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    for d, c in ((28, "#1f77b4"), (56, "#d62728")):
        s = S[(S.d == d) & S.variant.str.startswith("PCA k=")].copy()
        s["k"] = s.variant.str.extract(r"k=(\d+)").astype(int)
        s = s.sort_values("k")
        axs[0].plot(s.k, s.macro_auc, marker="o", color=c, label=f"PCA of click matrix, day {d}")
        a = S[(S.d == d) & (S.variant == "A raw (20)")].macro_auc.iloc[0]
        axs[0].axhline(a, color=c, ls=":", lw=1, label=f"A summary (20 features), day {d}")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("number of PCA components k")
    axs[0].set_ylabel("per-course mean AUC (unseen, LR)")
    axs[0].set_title("More components do not reach the summary features")
    axs[0].legend(fontsize=7)
    c28 = Cs[Cs.d == 28].set_index("component")
    x = np.arange(1, 11)
    axs[1].bar(x - 0.2, c28.loc[x, "var_share"], 0.4, label="share of click-matrix variance", color="#7f7f7f")
    axs[1].bar(x + 0.2, c28.loc[x, "course_eta2"], 0.4, label="share explained by course identity", color="#ff7f0e")
    ax2 = axs[1].twinx()
    ax2.plot(x, (c28.loc[x, "auc_heldout"] - 0.5).abs(), color="k", marker="o", label="|AUC - 0.5| vs withdrawal (held-out)")
    ax2.set_ylim(0, 0.1)
    ax2.set_ylabel("|AUC - 0.5|")
    axs[1].set_xlabel("principal component (day 28)")
    axs[1].set_title("Only component 1 carries withdrawal signal; component 2 is mostly the course")
    h1, l1 = axs[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axs[1].legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "fig10_pca_diagnosis.png", dpi=130)
    print("saved fig10")
