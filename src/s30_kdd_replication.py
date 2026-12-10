"""Step 30: second dataset - KDD Cup 2015 / XuetangX (39 courses, 72,395 enrollments, 30 days of daily event counts per student).

Data: Zenodo record 5913337 (KDDCup15.rar, processed by Wang et al. from the KDD Cup 2015 data), one csv per course.
Design (a transfer of the OULAD protocol, with a different outcome):
  cutoff d (days since the student's first observed day): features use days 0..d-1 only
  risk set : students with at least one event in the 3 days before d (still active; set KDD_RECENT=0 for 'any event before d')
  label    : "dropout" = no event at all in days d .. d+9 (the KDD Cup 2015 definition, 10-day inactivity window)
  A summary (16)  B course-relative (13: within-course percentiles / z-score + event-type shares)  C event-count matrix (7 types x d days)
  D PCA(k=10, 50) of C
  mixed = 5-fold stratified CV, unseen = leave-one-course-out (39 folds); score = mean per-course ROC-AUC.
Models are fixed (not tuned): LR C=0.1 balanced; LightGBM 200 trees, 15 leaves, lr 0.05, min_child 50; RF 200 trees, min_leaf 20.
usage: python s30_kdd_replication.py <dir with all_info_course*.csv>      outputs: results/kdd_*.csv
"""
import glob
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import RESULTS  # noqa: E402

EV = ["access", "discussion", "navigate", "page_close", "problem", "video", "wiki"]
H = 10
RECENT = os.environ.get('KDD_RECENT', '1') == '1'  # risk set = active in the last 3 days before d (still-active students)
CUTS = (5, 10, 20)


def load(folder):
    X, course, ids = [], [], []
    for i, f in enumerate(sorted(glob.glob(os.path.join(folder, "all_info_course*.csv")))):
        d = pd.read_csv(f).sort_values(["id", "delat_t"])
        n = d.id.nunique()
        arr = d[EV].values.reshape(n, 30, 7).astype(np.float32)
        X.append(arr); course += [i] * n; ids += list(d.id.unique())
    return np.concatenate(X), np.array(course), np.array(ids)


def pct(v, course):
    return pd.Series(v).groupby(course).rank(pct=True).values


def features(X, course, d):
    W = X[:, :d, :]
    day = W.sum(2)
    tot = day.sum(1)
    types = W.sum(1)
    act = (day > 0)
    last_act = np.where(act.any(1), d - 1 - np.argmax(act[:, ::-1], axis=1), -1)
    since = np.where(act.any(1), d - 1 - last_act, d)
    last3 = day[:, -3:].sum(1)
    first7 = day[:, :7].sum(1)
    A = np.column_stack([np.log1p(tot), np.log1p(types), act.sum(1), act.sum(1) / d, np.log1p(day.max(1)), (types > 0).sum(1),
                         np.log1p(last3), last3 / (tot + 1), since, np.log1p(first7), np.log1p(tot) - np.log1p(first7) * 0])
    A = A[:, :16] if A.shape[1] > 16 else A
    ltot = np.log1p(tot)
    z = ltot.copy()
    for c in np.unique(course):
        m = course == c
        z[m] = (ltot[m] - ltot[m].mean()) / (ltot[m].std() + 1e-6)
    share = types / (tot[:, None] + 1)
    B = np.column_stack([pct(ltot, course), pct(np.log1p(last3), course), pct(act.sum(1), course), pct((types > 0).sum(1), course),
                         pct(np.log1p(types[:, 4]), course), pct(np.log1p(types[:, 5]), course), pct(-since, course), z,
                         share[:, 4], share[:, 5], share[:, 1], last3 / (tot + 1), act.sum(1) / d])
    C = np.log1p(W.reshape(len(W), -1))
    return A, B, C


def model(name):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=300))
    if name == "RF":
        return RandomForestClassifier(200, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=1, random_state=42)
    return LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=50, n_jobs=1, random_state=42,
                          verbose=-1, class_weight="balanced")


def reps(A, B, C, tr, te):
    out = {"A": (A[tr], A[te]), "B": (B[tr], B[te]), "C": (C[tr], C[te])}
    p = PCA(min(50, C.shape[1] - 1), svd_solver="randomized", random_state=42).fit(C[tr])
    ptr, pte = p.transform(C[tr]), p.transform(C[te])
    out["PCA10"], out["PCA50"] = (ptr[:, :10], pte[:, :10]), (ptr, pte)
    return out


def run_split(A, B, C, y, tr, te, key, setting, d):
    rows = []
    for rep, (xtr, xte) in reps(A, B, C, tr, te).items():
        for mn in ("LR", "LGBM", "RF"):
            if mn == "RF" and rep not in ("A", "B"):
                continue
            if mn == "LGBM" and rep in ("C",):
                pass
            p = model(mn).fit(xtr, y[tr]).predict_proba(xte)[:, 1]
            rows.append(pd.DataFrame({"d": d, "setting": setting, "rep": rep, "model": mn, "key": key, "idx": te, "p": p}))
    return pd.concat(rows)


if __name__ == "__main__":
    X, course, ids = load(sys.argv[1])
    print("enrollments", len(X), "courses", len(np.unique(course)))
    allp, info = [], []
    for d in CUTS:
        A, B, C = features(X, course, d)
        y = (X[:, d:d + H, :].sum((1, 2)) == 0).astype(int)
        keep = np.where(X[:, max(0, d - 3):d, :].sum((1, 2)) > 0)[0] if RECENT else np.where(X[:, :d, :].sum((1, 2)) > 0)[0]
        print(f"d={d}: risk set {len(keep)}, dropout rate {y[keep].mean():.3f}")
        sub = lambda M: M[keep]
        A_, B_, C_, y_, c_ = sub(A), sub(B), sub(C), y[keep], course[keep]
        folds_u = [(np.where(c_ != c)[0], np.where(c_ == c)[0], c) for c in np.unique(c_)]
        folds_m = [(a, b, i) for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(A_, y_ * 100 + c_ % 100))]
        jobs = [(f, "unseen") for f in folds_u] + [(f, "mixed") for f in folds_m]
        res = Parallel(n_jobs=14)(delayed(run_split)(A_, B_, C_, y_, f[0], f[1], f[2], s, d) for f, s in jobs)
        r = pd.concat(res)
        r["y"] = y_[r.idx.values]; r["course"] = c_[r.idx.values]
        allp.append(r)
    r = pd.concat(allp)
    pc = r.groupby(["d", "setting", "rep", "model", "course"]).apply(
        lambda g: roc_auc_score(g.y, g.p) if g.y.nunique() == 2 else np.nan).rename("auc").reset_index()
    pc.to_csv(RESULTS / f"kdd_per_course{'' if RECENT else '_all'}.csv", index=False)
    m = pc.groupby(["d", "setting", "rep", "model"]).auc.mean().unstack("setting")
    m["gap"] = m["mixed"] - m["unseen"]
    m = m.reset_index()
    m.to_csv(RESULTS / f"kdd_summary{'' if RECENT else '_all'}.csv", index=False)
    pd.set_option("display.width", 200)
    print(m.round(3).to_string())
    u = pc[pc.setting == "unseen"].pivot_table(index=["d", "model", "course"], columns="rep", values="auc")
    for d in CUTS:
        for mn in ("LR", "LGBM", "RF"):
            t = u.loc[(d, mn)].dropna(subset=["A", "B"])
            diff = t.B - t.A
            print(f"d={d} {mn}: B-A mean {diff.mean():+.4f}  B>A in {(diff > 0).sum()}/{len(diff)} courses  Wilcoxon p={wilcoxon(diff).pvalue:.3g}")
