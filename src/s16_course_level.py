"""Step 12: uncertainty that counts courses, not students.

Per-offering (course x presentation) AUCs are the units. For B - A and for the mixed - unseen gap we report the mean difference,
the number of offerings / courses in which it is positive, an exact sign-flip permutation test over courses (7 courses) and a
course-cluster bootstrap interval. Also checks whether pooling the 5 mixed folds before computing a per-course AUC matters.
"""
import itertools
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS  # noqa: E402

runs = pd.read_parquet(CACHE / "all_runs.parquet", columns=["d", "setting", "fold", "rep", "model", "eid", "module", "y", "p_raw"])
runs = runs[runs.rep.isin(["A", "B"]) & runs.model.isin(["LR", "LGBM", "RF"])]
pres = pd.concat([pd.read_parquet(CACHE / f"meta_d{d}.parquet")[["eid", "pres"]].assign(d=d) for d in sorted(runs.d.unique())])
runs = runs.merge(pres, on=["d", "eid"], how="left")


def auc(g):
    return roc_auc_score(g.y, g.p_raw) if g.y.nunique() == 2 else np.nan


off = runs.groupby(["d", "setting", "rep", "model", "module", "pres"]).apply(auc).rename("auc").reset_index()
off.to_csv(RESULTS / "offering_auc.csv", index=False)


def signflip_p(x):
    x = np.asarray(x)
    obs = abs(x.mean())
    means = [abs((x * np.array(s)).mean()) for s in itertools.product([-1, 1], repeat=len(x))]
    return float(np.mean(np.array(means) >= obs - 1e-12))


def summarise(per_off, label, d, model, rng):
    per_off = per_off.dropna()
    per_course = per_off.groupby("module")["diff"].mean()
    boots = [per_course.values[rng.integers(0, len(per_course), len(per_course))].mean() for _ in range(5000)]
    try:
        wp = wilcoxon(per_off["diff"]).pvalue
    except ValueError:
        wp = np.nan
    return {"contrast": label, "d": d, "model": model, "n_offerings": len(per_off), "mean_diff_offering": per_off["diff"].mean(),
            "offerings_positive": int((per_off["diff"] > 0).sum()), "n_courses": len(per_course), "courses_positive": int((per_course > 0).sum()),
            "mean_diff_course": per_course.mean(), "course_boot_lo": np.percentile(boots, 2.5), "course_boot_hi": np.percentile(boots, 97.5),
            "signflip_p_courses": signflip_p(per_course.values), "wilcoxon_p_offerings": wp}


rng = np.random.default_rng(0)
rows = []
for d in sorted(off.d.unique()):
    for model in ("LR", "LGBM", "RF"):
        u = off[(off.d == d) & (off.setting == "unseen") & (off.model == model)].pivot_table(index=["module", "pres"], columns="rep", values="auc")
        if {"A", "B"} <= set(u.columns):
            rows.append(summarise((u.B - u.A).rename("diff").reset_index(), "B - A (unseen)", d, model, rng))
        for rep in ("A", "B"):
            g = off[(off.d == d) & (off.model == model) & (off.rep == rep)].pivot_table(index=["module", "pres"], columns="setting", values="auc")
            if {"mixed", "unseen"} <= set(g.columns):
                rows.append(summarise((g.mixed - g.unseen).rename("diff").reset_index(), f"mixed - unseen ({rep})", d, model, rng))
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "course_level_tests.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))

# does pooling the five mixed folds before computing a per-course AUC matter?
rows = []
for (d, rep, model), g in runs[runs.setting == "mixed"].groupby(["d", "rep", "model"]):
    pooled = g.groupby("module").apply(auc).mean()
    perfold = g.groupby(["module", "fold"]).apply(auc).groupby("module").mean().mean()
    rows.append({"d": d, "rep": rep, "model": model, "macro_auc_pooled_folds": pooled, "macro_auc_mean_over_folds": perfold})
mf = pd.DataFrame(rows)
mf["diff"] = mf.macro_auc_mean_over_folds - mf.macro_auc_pooled_folds
mf.to_csv(RESULTS / "mixed_fold_vs_pooled.csv", index=False)
print("\nmixed per-course AUC: mean over folds minus pooled folds: mean %.4f, max abs %.4f" % (mf["diff"].mean(), mf["diff"].abs().max()))
