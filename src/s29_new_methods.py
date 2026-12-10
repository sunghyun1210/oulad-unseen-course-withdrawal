"""Step 29: seven further attempts to improve transfer to unseen courses (leave-one-course-out, d = 28, 56).

All use a plain standardised LR (C = 0.1, balanced) so that differences come from the representation / training scheme, and are
scored by per-course ROC-AUC.  Every variant is reported, whatever the outcome (13 variants; none was chosen after seeing results).
  Bplus      all A features turned into within-offering percentiles (+ share features, no_assessment_due, prior attempts, credits)
  CORAL_A/B  CORAL: centre and re-colour training features to the covariance of the unlabeled test course (no labels used)
  invariant  keep only features whose univariate AUC has the same sign in every training course and |AUC-0.5|>=0.02 in each
  ens_A/B    average of one LR per training course
  trend      A + B + trend features (last-7 vs previous-7 clicks, days since last activity, longest gap) and their percentiles
  demo       A / B + demographics (IMD, education, age band, gender, disability): an upper bound, not a recommendation
  h7/h14/h28 target "withdraws within the next 7/14/28 days" instead of "withdraws later" (a different task; unseen and mixed)
usage: python s29_new_methods.py     outputs: results/new_methods.csv (+ _raw)
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import fractional_matrix_power
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import CACHE, RESULTS  # noqa: E402
from features import A_COLS, B_COLS  # noqa: E402

(CACHE / "ext").mkdir(exist_ok=True)
KEY = ["code_module", "code_presentation", "id_student"]
A_REL = ["log_total_clicks", "log_clicks_last7", "log_clicks_first_week", "log_clicks_prestart", "active_days", "active_ratio",
         "log_max_daily", "log_mean_daily_active", "n_types_used", "recent_ratio", "n_sub", "n_late", "mean_days_early",
         "date_registration", "studied_credits"]
BPLUS_PLAIN = ["num_of_prev_attempts", "submitted_share", "late_share", "no_assessment_due", "any_sub"]


def lr(Xtr, ytr, Xte, w=None):
    Xtr, Xte = ek._fill(np.asarray(Xtr, float), np.asarray(Xte, float))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=300))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def pct_by(df, cols, coh):
    return df[cols].groupby(coh).rank(pct=True).add_prefix("p_")


def trend_feats(d, meta):
    out = CACHE / "ext" / f"trend_d{d}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    daily = pd.read_parquet(CACHE / "daily_clicks.parquet")
    daily = daily[daily.date <= d].groupby(KEY + ["date"], as_index=False).sum_click.sum()
    k = daily.merge(meta[KEY + ["eid"]], on=KEY)
    g = k.groupby("eid")
    last = g.date.max()
    c7 = k[k.date > d - 7].groupby("eid").sum_click.sum()
    p7 = k[(k.date > d - 14) & (k.date <= d - 7)].groupby("eid").sum_click.sum()
    gap = k.sort_values(["eid", "date"]).groupby("eid").date.apply(lambda s: np.max(np.diff(np.r_[s.min(), s.values, d])) if len(s) else d)
    t = pd.DataFrame(index=meta.eid.values)
    t["days_since_last"] = d - last.reindex(t.index).fillna(-26)
    t["trend_7v7"] = np.log1p(c7.reindex(t.index).fillna(0)) - np.log1p(p7.reindex(t.index).fillna(0))
    t["longest_gap"] = gap.reindex(t.index).fillna(d + 26)
    t.to_parquet(out)
    return t


def demo_feats(meta):
    e = pd.read_parquet(CACHE / "enrollments.parquet")[KEY + ["gender", "disability", "age_band", "imd_band", "highest_education"]]
    m = meta[KEY].merge(e, on=KEY, how="left")
    imd = {"0-10%": 0, "10-20": 1, "20-30%": 2, "30-40%": 3, "40-50%": 4, "50-60%": 5, "60-70%": 6, "70-80%": 7, "80-90%": 8, "90-100%": 9}
    edu = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2, "HE Qualification": 3, "Post Graduate Qualification": 4}
    return pd.DataFrame({"imd": m.imd_band.map(imd), "edu": m.highest_education.map(edu), "age": m.age_band.map({"0-35": 0, "35-55": 1, "55<=": 2}),
                         "female": (m.gender == "F").astype(float), "disab": (m.disability == "Y").astype(float)}).values


def coral(Xs, Xt, eps=1.0):
    mu_s, sd = Xs.mean(0), Xs.std(0) + 1e-6
    Zs, Zt = (Xs - mu_s) / sd, (Xt - Xt.mean(0)) / sd
    Cs = np.cov(Zs, rowvar=False) + eps * np.eye(Zs.shape[1])
    Ct = np.cov(Zt, rowvar=False) + eps * np.eye(Zs.shape[1])
    W = np.real(fractional_matrix_power(Cs, -0.5)) @ np.real(fractional_matrix_power(Ct, 0.5))
    return Zs @ W, Zt


def uni_auc(x, y):
    r = rankdata(x)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def job(d, fold_i):
    meta, f, _ = ek.load(d)
    tr, te, mod = ek.unseen_splits(meta)[fold_i]
    y = meta.withdrawn.values
    coh = meta.pres.values
    f = f.reset_index(drop=True)
    rows = []
    add = lambda v, auc: rows.append({"d": d, "module": mod, "variant": v, "auc": auc})
    sc = lambda X, yy=y: roc_auc_score(yy[te], lr(X[tr], yy[tr], X[te]))
    A, B = f[A_COLS].values, f[B_COLS].values
    add("A", sc(A)); add("B", sc(B))
    # Bplus
    P = pct_by(f.fillna(f.median()), A_REL, coh)
    Bp = np.column_stack([P.values, f[BPLUS_PLAIN].values])
    add("Bplus (all features within-offering)", sc(Bp))
    # CORAL
    for nm, X in (("CORAL on A", A), ("CORAL on B", B)):
        Xf = np.asarray(X, float); Xtr_, Xte_ = ek._fill(Xf[tr], Xf[te])
        zs, zt = coral(Xtr_, Xte_)
        m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300).fit(zs, y[tr])
        add(nm, roc_auc_score(y[te], m.predict_proba(zt)[:, 1]))
    # invariant feature selection (pool: A + B columns)
    pool = list(dict.fromkeys(A_COLS + B_COLS))
    Xp = f[pool].fillna(f[pool].median()).values
    keep = []
    for j in range(len(pool)):
        a = []
        for c in np.unique(meta.code_module.values[tr]):
            idx = tr[meta.code_module.values[tr] == c]
            if y[idx].min() == y[idx].max() or np.ptp(Xp[idx, j]) == 0:
                a.append(0.5); continue
            a.append(uni_auc(Xp[idx, j], y[idx]))
        a = np.array(a) - 0.5
        if (np.all(a >= 0.02) or np.all(a <= -0.02)):
            keep.append(j)
    if keep:
        add("invariant-sign feature selection", sc(Xp[:, keep]))
        rows[-1]["n_features"] = len(keep)
    # per-course ensemble
    for nm, X in (("course ensemble on A", A), ("course ensemble on B", B)):
        ps = []
        for c in np.unique(meta.code_module.values[tr]):
            idx = tr[meta.code_module.values[tr] == c]
            ps.append(lr(X[idx], y[idx], X[te]))
        add(nm, roc_auc_score(y[te], np.mean(ps, 0)))
    # trend
    t = trend_feats(d, meta).reset_index(drop=True)
    T = np.column_stack([t.values, pct_by(t, list(t.columns), coh).values])
    add("A + B + trend features", sc(np.column_stack([A, B, T])))
    add("B + trend features", sc(np.column_stack([B, T])))
    # demographics
    D = demo_feats(meta)
    add("A + demographics (upper bound)", sc(np.column_stack([A, D])))
    add("B + demographics (upper bound)", sc(np.column_stack([B, D])))
    # short horizon target
    e = pd.read_parquet(CACHE / "enrollments.parquet")[KEY + ["date_unregistration"]]
    ur = meta[KEY].merge(e, on=KEY, how="left").date_unregistration.values
    for h in (7, 14, 28):
        yh = ((ur > d) & (ur <= d + h)).astype(int)
        if yh[tr].sum() > 5 and yh[te].min() != yh[te].max():
            for nm, X in (("A", A), ("B", B)):
                add(f"horizon {h} days, {nm}", roc_auc_score(yh[te], lr(X[tr], yh[tr], X[te])))
    return rows


def horizon_mixed(d):
    meta, f, _ = ek.load(d)
    e = pd.read_parquet(CACHE / "enrollments.parquet")[KEY + ["date_unregistration"]]
    ur = meta[KEY].merge(e, on=KEY, how="left").date_unregistration.values
    out = []
    for h in (14,):
        yh = ((ur > d) & (ur <= d + h)).astype(int)
        for nm, cols in (("A", A_COLS), ("B", B_COLS)):
            X = f[cols].values
            aucs = []
            for tr, te, _ in ek.mixed_splits(meta):
                p = lr(X[tr], yh[tr], X[te])
                aucs.append(pd.DataFrame({"m": meta.code_module.values[te], "y": yh[te], "p": p}))
            a = pd.concat(aucs)
            out.append({"d": d, "variant": f"horizon {h} days MIXED, {nm}",
                        "auc": np.mean([roc_auc_score(g.y, g.p) for _, g in a.groupby("m") if g.y.nunique() == 2])})
    return out


if __name__ == "__main__":
    res = Parallel(n_jobs=14)(delayed(job)(d, i) for d in (28, 56) for i in range(7))
    df = pd.DataFrame([r for x in res for r in x])
    df.to_csv(RESULTS / "new_methods_raw.csv", index=False)
    s = df.groupby(["d", "variant"]).agg(auc=("auc", "mean"), n_courses=("auc", "size"), n_feat=("n_features", "mean")).reset_index()
    pc = df.pivot_table(index=["d", "module"], columns="variant", values="auc")
    for base in ("A", "B"):
        s[f"courses_gt_{base}"] = [int((pc.loc[dd, v] > pc.loc[dd, base]).sum()) if v in pc else np.nan for dd, v in zip(s.d, s.variant)]
    mm = pd.DataFrame([r for d in (28, 56) for r in horizon_mixed(d)])
    s = pd.concat([s, mm])
    s.to_csv(RESULTS / "new_methods.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.pivot_table(index="variant", columns="d", values="auc").round(3))
    print(s.pivot_table(index="variant", columns="d", values="courses_gt_A"))
    print(s.pivot_table(index="variant", columns="d", values="courses_gt_B"))
    print(s.pivot_table(index="variant", columns="d", values="n_feat"))
