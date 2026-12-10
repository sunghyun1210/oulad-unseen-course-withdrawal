"""Step 31: third dataset check - XuetangX (19 courses, 23,839 enrollments, 35 days of daily counts of 22 event types per student).

Data: Zenodo record 5913337 (XuetangX.rar), one csv per course; label `truth` = dropout flag supplied with the data (not defined by me).
Same protocol as s30 (see there): cutoffs d = 7, 14, 21, 28 days since the student's first observed day, features from days 0..d-1,
mixed (5-fold) vs unseen (leave-one-course-out, 19 folds), per-course ROC-AUC, fixed untuned LR / LightGBM / RF, A / B / C / PCA.
Both risk sets are reported (decided before running): "all" = every enrollment, "recent" = at least one event in the 3 days before d.
A (summary) adds problem-correctness features; B = within-course percentiles / z-score + event shares + correct ratio.
usage: python s31_xuetangx_replication.py <dir with course*_add_delta.csv>     outputs: results/xt_summary_{all,recent}.csv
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
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import RESULTS  # noqa: E402
from s30_kdd_replication import pct, run_split  # noqa: E402

NDAY = 35
CUTS = (7, 14, 21, 28)


def load(folder):
    X, y, course = [], [], []
    for i, f in enumerate(sorted(glob.glob(os.path.join(folder, "**", "course*_add_delta.csv"), recursive=True))):
        d = pd.read_csv(f).sort_values(["enroll_id", "delat_t"])
        ev = [c for c in d.columns if c not in ("Unnamed: 0", "enroll_id", "truth", "sum", "has_behaviors", "delat_t")]
        n = d.enroll_id.nunique()
        X.append(d[ev].values.reshape(n, NDAY, len(ev)).astype(np.float32))
        y += list(d.groupby("enroll_id", sort=True).truth.max().values); course += [i] * n
    return np.concatenate(X), np.array(y, int), np.array(course), ev


def features(X, course, d, ev):
    ix = {e: i for i, e in enumerate(ev)}
    W = X[:, :d, :]
    day = W.sum(2)
    tot = day.sum(1)
    types = W.sum(1)
    act = day > 0
    since = np.where(act.any(1), np.argmax(act[:, ::-1], axis=1), d)
    last3 = day[:, -3:].sum(1)
    first7 = day[:, :7].sum(1)
    vid = types[:, [ix["load_video"], ix["play_video"], ix["pause_video"], ix["seek_video"], ix["stop_video"]]].sum(1)
    prob = types[:, ix["problem_check"]]
    corr = types[:, ix["problem_check_correct"]]
    crat = corr / (prob + 1)
    forum = types[:, [ix["click_forum"], ix["create_comment"], ix["create_thread"]]].sum(1)
    ltot = np.log1p(tot)
    A = np.column_stack([ltot, np.log1p(vid), np.log1p(prob), np.log1p(corr), crat, np.log1p(forum), act.sum(1), act.sum(1) / d,
                         np.log1p(day.max(1)), (types > 0).sum(1), np.log1p(last3), last3 / (tot + 1), since, np.log1p(first7),
                         np.log1p(types[:, ix["click_courseware"]]), np.log1p(types[:, ix["click_progress"]])])
    z = ltot.copy()
    for c in np.unique(course):
        m = course == c
        z[m] = (ltot[m] - ltot[m].mean()) / (ltot[m].std() + 1e-6)
    B = np.column_stack([pct(ltot, course), pct(np.log1p(last3), course), pct(act.sum(1), course), pct((types > 0).sum(1), course),
                         pct(np.log1p(prob), course), pct(np.log1p(vid), course), pct(-since, course), z, crat, vid / (tot + 1),
                         prob / (tot + 1), forum / (tot + 1), last3 / (tot + 1), act.sum(1) / d])
    return A, B, np.log1p(W.reshape(len(W), -1))


if __name__ == "__main__":
    X, y, course, ev = load(sys.argv[1])
    print("enrollments", len(X), "courses", len(np.unique(course)), "event types", len(ev), "dropout rate", y.mean().round(3))
    for risk in os.environ.get("XT_RISKS", "all,recent").split(","):
        allp = []
        for d in CUTS:
            A, B, C = features(X, course, d, ev)
            keep = np.arange(len(X)) if risk == "all" else np.where(X[:, d - 3:d, :].sum((1, 2)) > 0)[0]
            A_, B_, C_, y_, c_ = A[keep], B[keep], C[keep], y[keep], course[keep]
            print(f"[{risk}] d={d}: risk set {len(keep)}, dropout rate {y_.mean():.3f}")
            if len(keep) < 3000:
                print("   skipped: risk set too small for 19-course leave-one-out"); continue
            folds_u = [(np.where(c_ != c)[0], np.where(c_ == c)[0], c) for c in np.unique(c_)]
            folds_m = [(a, b, i) for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(A_, y_ * 100 + c_))]
            res = Parallel(n_jobs=14)(delayed(run_split)(A_, B_, C_, y_, f[0], f[1], f[2], s, d)
                                      for f, s in [(f, "unseen") for f in folds_u] + [(f, "mixed") for f in folds_m])
            r = pd.concat(res)
            r["y"] = y_[r.idx.values]; r["course"] = c_[r.idx.values]
            allp.append(r)
        r = pd.concat(allp)
        pc = r.groupby(["d", "setting", "rep", "model", "course"]).apply(
            lambda g: roc_auc_score(g.y, g.p) if g.y.nunique() == 2 else np.nan).rename("auc").reset_index()
        pc.to_csv(RESULTS / f"xt_per_course_{risk}.csv", index=False)
        m = pc.groupby(["d", "setting", "rep", "model"]).auc.mean().unstack("setting")
        m["gap"] = m["mixed"] - m["unseen"]
        m = m.reset_index()
        m.to_csv(RESULTS / f"xt_summary_{risk}.csv", index=False)
        pd.set_option("display.width", 200)
        print(f"==== risk set: {risk}")
        print(m.pivot_table(index=["rep", "model"], columns="d", values=["unseen", "gap"]).round(3).to_string())
        u = pc[pc.setting == "unseen"].pivot_table(index=["d", "model", "course"], columns="rep", values="auc")
        for d in sorted(pc.d.unique()):
            for mn in ("LR", "LGBM", "RF"):
                t = u.loc[(d, mn)].dropna(subset=["A", "B"])
                diff = t.B - t.A
                print(f"d={d} {mn}: B-A {diff.mean():+.4f}  B>A in {(diff > 0).sum()}/{len(diff)}  Wilcoxon p={wilcoxon(diff).pvalue:.3g}")
