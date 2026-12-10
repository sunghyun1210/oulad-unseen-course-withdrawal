"""Step 26: three additional hypotheses (unseen courses, logistic regression, d = 28 and 56).

H5 more training courses help?  Hold out one course, train on every subset of k of the other six courses
   (all subsets if <= 8, else 8 random ones), k = 1..6, representations A and B.
H6 which part of B carries the gain?  B minus a feature group, and one group alone (plus A + the same groups).
H7 subgroup audit: per-subgroup AUC, flag rate, recall and false-positive rate of the main run (tuned LR, seed 42,
   unseen courses, stored F1 threshold) for gender, disability, age band, IMD band, prior education.
H5/H6 use a plain standardised LR (C = 0.1, balanced), not tuned, because k = 1 has no inner course folds.
Every hypothesis is reported, whatever the outcome.

usage: python s26_new_hypotheses.py
outputs: results/hyp_ntrain.csv, results/hyp_b_ablation.csv, results/hyp_subgroups.csv
"""
import itertools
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
from common import CACHE, RESULTS  # noqa: E402
from features import A_COLS, B_COLS  # noqa: E402

BASE = ["num_of_prev_attempts", "studied_credits"]
PCT = ["rel_reg_pct", "rel_total_clicks_pct", "rel_recent_clicks_pct", "rel_active_days_pct", "rel_types_pct",
       "rel_log_total_z", "rel_nsub_pct"]
SHARE = ["submitted_share", "late_share"]
NOASM = ["no_assessment_due"]


def fit_auc(f, y, tr, te, cols):
    Xtr, Xte = ek._fill(f[cols].values[tr].astype(float), f[cols].values[te].astype(float))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=300)).fit(Xtr, y[tr])
    return roc_auc_score(y[te], m.predict_proba(Xte)[:, 1])


def job(d, fold_i):
    meta, f, _ = ek.load(d)
    tr, te, mod = ek.unseen_splits(meta)[fold_i]
    y = meta.withdrawn.values
    others = sorted(set(meta.code_module) - {mod})
    rng = np.random.default_rng(42 + fold_i)
    n_rows, a_rows = [], []
    for k in range(1, 7):
        subs = list(itertools.combinations(others, k))
        if len(subs) > 8:
            subs = [subs[i] for i in rng.choice(len(subs), 8, replace=False)]
        for s in subs:
            trk = tr[np.isin(meta.code_module.values[tr], s)]
            for rep, cols in (("A", A_COLS), ("B", B_COLS)):
                n_rows.append({"d": d, "module": mod, "k": k, "train": "+".join(s), "rep": rep, "auc": fit_auc(f, y, trk, te, cols)})
    variants = {
        "B full": B_COLS, "B - percentile block": BASE + SHARE + NOASM, "B - share block": BASE + PCT + NOASM,
        "B - no_assessment_due": BASE + PCT + SHARE, "B - base (prev attempts, credits)": PCT + SHARE + NOASM,
        "percentile block only": PCT, "share block only": SHARE, "A": A_COLS,
        "A + percentile block": list(dict.fromkeys(A_COLS + PCT)), "A + share block": list(dict.fromkeys(A_COLS + SHARE)),
    }
    for name, cols in variants.items():
        a_rows.append({"d": d, "module": mod, "variant": name, "n_features": len(cols), "auc": fit_auc(f, y, tr, te, cols)})
    return n_rows, a_rows


def subgroups():
    enr = pd.read_parquet(CACHE / "enrollments.parquet")
    runs = pd.read_parquet(CACHE / "all_runs.parquet")
    runs = runs[(runs.setting == "unseen") & (runs.model == "LR") & runs.rep.isin(["A", "B"]) & runs.d.isin([28, 56])]
    out = []
    for d in (28, 56):
        meta = pd.read_parquet(CACHE / f"meta_d{d}.parquet")[["eid", "code_module", "code_presentation", "id_student"]]
        meta = meta.merge(enr[["code_module", "code_presentation", "id_student", "gender", "disability", "age_band", "imd_band",
                               "highest_education"]], on=["code_module", "code_presentation", "id_student"], how="left")
        meta["imd_band"] = meta.imd_band.fillna("missing")
        meta["imd_group"] = meta.imd_band.map(lambda s: "missing" if s == "missing" else ("0-30%" if s in ("0-10%", "10-20", "20-30%") else ("30-70%" if s in ("30-40%", "40-50%", "50-60%", "60-70%") else "70-100%")))
        for rep in ("A", "B"):
            r = runs[(runs.d == d) & (runs.rep == rep)].merge(meta.drop(columns="code_module"), on="eid")
            r["flag"] = r.p_cal >= r.thr
            for attr in ("gender", "disability", "age_band", "imd_group", "highest_education"):
                for g, s in r.groupby(attr):
                    if len(s) < 200 or s.y.sum() < 20:
                        continue
                    aucs = [roc_auc_score(t.y, t.p_cal) for _, t in s.groupby("module") if t.y.nunique() == 2 and len(t) >= 50]
                    out.append({"d": d, "rep": rep, "attribute": attr, "group": g, "n": len(s), "withdraw_rate": s.y.mean(),
                                "auc_mean_over_courses": np.mean(aucs), "n_courses": len(aucs), "flag_rate": s.flag.mean(),
                                "recall": s.flag[s.y == 1].mean(), "fpr": s.flag[s.y == 0].mean(),
                                "precision": s.y[s.flag].mean() if s.flag.any() else np.nan})
    return pd.DataFrame(out)


if __name__ == "__main__":
    res = Parallel(n_jobs=14)(delayed(job)(d, i) for d in (28, 56) for i in range(7))
    n = pd.DataFrame([r for x, _ in res for r in x])
    a = pd.DataFrame([r for _, x in res for r in x])
    n.to_csv(RESULTS / "hyp_ntrain_raw.csv", index=False)
    a.to_csv(RESULTS / "hyp_b_ablation_raw.csv", index=False)
    cur = n.groupby(["d", "rep", "k", "module"]).auc.mean().groupby(["d", "rep", "k"]).agg(["mean", "std"]).reset_index()
    cur.to_csv(RESULTS / "hyp_ntrain.csv", index=False)
    ab = a.groupby(["d", "variant"]).auc.mean().unstack("d").reset_index()
    ab.to_csv(RESULTS / "hyp_b_ablation.csv", index=False)
    sg = subgroups()
    sg.to_csv(RESULTS / "hyp_subgroups.csv", index=False)
    pd.set_option("display.width", 200)
    print(cur.pivot_table(index="k", columns=["d", "rep"], values="mean").round(3))
    print(ab.round(3))
    print(sg.round(3).to_string())
