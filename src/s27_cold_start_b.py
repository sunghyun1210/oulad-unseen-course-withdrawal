"""Step 27: does B still work when the test course's reference distribution comes from only a few students (or none)?

B's percentile / z-score features use the distribution of the *test offering* (features only, no labels).  Here the
reference distribution for the held-out offerings is built from
  all     : every student of the offering (main run)
  m=N     : a random sample of N students of the offering (5 draws)
  pooled  : the training courses pooled (no information from the test course at all)
Training rows keep their own full-offering B.  Unseen courses, plain standardised LR (C = 0.1), per-course AUC, d = 28, 56.
usage: python s27_cold_start_b.py     outputs: results/cold_start_b.csv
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
from common import RESULTS  # noqa: E402
from features import A_COLS, B_COLS  # noqa: E402

# (B column, raw column it is a percentile of; sign)
PCT = {"rel_reg_pct": ("date_registration", -1), "rel_total_clicks_pct": ("log_total_clicks", 1),
       "rel_recent_clicks_pct": ("log_clicks_last7", 1), "rel_active_days_pct": ("active_days", 1),
       "rel_types_pct": ("n_types_used", 1), "rel_nsub_pct": ("n_sub", 1)}


def ecdf_pct(x, ref):
    ref = np.sort(ref)
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + hi) / 2 / len(ref)  # mid-rank, in [0, 1]


def b_from_ref(f, rows, ref_rows_by_row):
    """Recompute the B columns of `rows` (index array) against a reference set given per row (array of index arrays)."""
    out = f[B_COLS].iloc[rows].copy()
    med = f.date_registration.median()
    for i, (r, refs) in enumerate(zip(rows, ref_rows_by_row)):
        pass
    return out


def rebuild(f, te, ref_idx_by_offering, pres):
    """Rebuild B for test rows; ref_idx_by_offering[pres] = indices used as reference for that offering (or all test rows if None)."""
    out = f[B_COLS].iloc[te].copy()
    p = pres[te]
    for o in np.unique(p):
        sel = np.where(p == o)[0]
        ref = ref_idx_by_offering(o)
        for col, (raw, sgn) in PCT.items():
            x = f[raw].iloc[te[sel]].fillna(f[raw].median()).values * sgn
            r = f[raw].iloc[ref].fillna(f[raw].median()).values * sgn
            v = ecdf_pct(x, r)
            if col == "rel_nsub_pct":
                v = np.where(f.no_assessment_due.iloc[te[sel]].values == 1, 0.0, v)
            out.iloc[sel, out.columns.get_loc(col)] = v
        lt = f.log_total_clicks.iloc[ref]
        out.iloc[sel, out.columns.get_loc("rel_log_total_z")] = (f.log_total_clicks.iloc[te[sel]].values - lt.mean()) / (lt.std() + 1e-6)
    return out


def fit(Xtr, ytr, Xte):
    Xtr, Xte = ek._fill(Xtr, Xte)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=300)).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def job(d, fold_i):
    meta, f, _ = ek.load(d)
    tr, te, mod = ek.unseen_splits(meta)[fold_i]
    y = meta.withdrawn.values
    pres = meta.pres.values
    rows = []
    Xtr = f[B_COLS].values[tr].astype(float)
    res = lambda name, Xte, rep=0: rows.append({"d": d, "module": mod, "variant": name, "rep": rep,
                                                 "auc": roc_auc_score(y[te], fit(Xtr, y[tr], Xte.astype(float))) if False else np.nan})
    def auc(Xte):
        return roc_auc_score(y[te], fit(Xtr, y[tr], np.asarray(Xte, float)))
    rows.append({"d": d, "module": mod, "variant": "A", "rep": 0,
                 "auc": roc_auc_score(y[te], fit(f[A_COLS].values[tr].astype(float), y[tr], f[A_COLS].values[te].astype(float)))})
    rows.append({"d": d, "module": mod, "variant": "B all (main)", "rep": 0, "auc": auc(f[B_COLS].values[te])})
    for m in (20, 50, 200):
        for rep in range(5):
            rng = np.random.default_rng(1000 * rep + m + fold_i)
            def ref(o, m=m, rng=rng):
                idx = te[pres[te] == o]
                return rng.choice(idx, min(m, len(idx)), replace=False)
            rows.append({"d": d, "module": mod, "variant": f"B ref m={m}", "rep": rep, "auc": auc(rebuild(f, te, ref, pres).values)})
    pooled = lambda o: tr
    rows.append({"d": d, "module": mod, "variant": "B ref pooled train courses", "rep": 0, "auc": auc(rebuild(f, te, pooled, pres).values)})
    return rows


if __name__ == "__main__":
    res = Parallel(n_jobs=14)(delayed(job)(d, i) for d in (28, 56) for i in range(7))
    df = pd.DataFrame([r for x in res for r in x])
    df.to_csv(RESULTS / "cold_start_b_raw.csv", index=False)
    s = df.groupby(["d", "variant", "module"]).auc.mean().groupby(["d", "variant"]).agg(["mean", "std"]).reset_index()
    s.to_csv(RESULTS / "cold_start_b.csv", index=False)
    print(s.pivot(index="variant", columns="d", values="mean").round(3))
    # per-course difference vs A and vs full B
    pc = df.groupby(["d", "variant", "module"]).auc.mean().unstack("variant")
    for v in [c for c in pc.columns if c not in ("A",)]:
        print(v, "courses better than A:", (pc[v] > pc["A"]).groupby("d").sum().to_dict())
