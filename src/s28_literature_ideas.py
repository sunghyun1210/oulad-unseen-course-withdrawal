"""Step 28: two ideas from the transfer-learning literature on MOOCs (unseen courses, plain LR C=0.1, d = 28, 56).

M  course meta-features (cf. Swamy et al., 2022): add to B a STEM/social-science flag, log number of assessments of the
   module and the offering length (days).  With only six training courses these are nearly course identifiers.
F  few-shot adaptation (cf. Boyer & Veeramachaneni, 2015/2016; Ding et al., 2018): train on the training courses plus m labelled
   students of the new offering (m = 50, 200, 1000, weight 5) and score the remaining students; labels of the m students would
   in practice be known only later, so this is an optimistic bound on what a little target data can buy.  5 random draws.
usage: python s28_literature_ideas.py     outputs: results/lit_ideas.csv
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import RESULTS, read_csv  # noqa: E402
from features import A_COLS, B_COLS  # noqa: E402

STEM = {"CCC", "DDD", "EEE", "FFF"}


def fit_pred(Xtr, ytr, Xte, w=None):
    Xtr, Xte = ek._fill(Xtr, Xte)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=300))
    m.fit(Xtr, ytr, logisticregression__sample_weight=w)
    return m.predict_proba(Xte)[:, 1]


def job(d, fold_i):
    meta, f, _ = ek.load(d)
    tr, te, mod = ek.unseen_splits(meta)[fold_i]
    y = meta.withdrawn.values
    asm = read_csv("assessments").groupby("code_module").size()
    length = read_csv("courses").set_index(["code_module", "code_presentation"]).module_presentation_length
    g = f[B_COLS].copy()
    g["m_stem"] = meta.code_module.isin(STEM).astype(float).values
    g["m_log_nasm"] = np.log(meta.code_module.map(asm).values.astype(float))
    g["m_length"] = [length[(a, b)] for a, b in zip(meta.code_module, meta.code_presentation)]
    M = B_COLS + ["m_stem", "m_log_nasm", "m_length"]
    Bv, Av = f[B_COLS].values.astype(float), f[A_COLS].values.astype(float)
    rows = []
    add = lambda v, rep, auc: rows.append({"d": d, "module": mod, "variant": v, "rep": rep, "auc": auc})
    add("B", 0, roc_auc_score(y[te], fit_pred(Bv[tr], y[tr], Bv[te])))
    add("B + course meta-features", 0, roc_auc_score(y[te], fit_pred(g[M].values[tr].astype(float), y[tr], g[M].values[te].astype(float))))
    for rep_name, X in (("A", Av), ("B", Bv)):
        for m in (50, 200, 1000):
            if m > len(te) // 2:
                continue  # course too small for this sample size
            for rep in range(5):
                rng = np.random.default_rng(7 * rep + m + fold_i)
                lab = rng.choice(te, m, replace=False)
                rest = np.setdiff1d(te, lab)
                if y[lab].sum() < 2 or y[rest].min() == y[rest].max():
                    continue
                base = roc_auc_score(y[rest], fit_pred(X[tr], y[tr], X[rest]))
                trn = np.concatenate([tr, lab])
                w = np.concatenate([np.ones(len(tr)), np.full(len(lab), 5.0)])
                ad = roc_auc_score(y[rest], fit_pred(X[trn], y[trn], X[rest], w))
                add(f"{rep_name} base (rest of course)", rep, base) if m == 50 else None
                add(f"{rep_name} + {m} labelled students", rep, ad)
                add(f"{rep_name} base m={m}", rep, base)
    return rows


if __name__ == "__main__":
    res = Parallel(n_jobs=14)(delayed(job)(d, i) for d in (28, 56) for i in range(7))
    df = pd.DataFrame([r for x in res for r in x])
    df.to_csv(RESULTS / "lit_ideas_raw.csv", index=False)
    s = df.groupby(["d", "variant", "module"]).auc.mean().groupby(["d", "variant"]).mean().reset_index()
    s.to_csv(RESULTS / "lit_ideas.csv", index=False)
    print(s.pivot(index="variant", columns="d", values="auc").round(3))
