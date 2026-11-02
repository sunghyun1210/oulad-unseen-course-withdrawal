"""Step 5b: aggregate all runs into the tables used by RQ1-RQ3."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import CACHE, RESULTS  # noqa: E402

runs = pd.concat([pd.read_parquet(p) for p in sorted((CACHE / "runs").glob("*.parquet"))], ignore_index=True)
runs.to_parquet(CACHE / "all_runs.parquet")
print("prediction rows", len(runs), "configs", runs.groupby(["d", "setting", "rep", "model"]).ngroups)

KEYS = ["d", "setting", "rep", "model"]


def agg(g):
    y = g.y.values
    thr_p = g.p_cal.values >= g.thr.values  # per-row threshold learned on the training rows of its fold
    tp = (thr_p & (y == 1)).sum()
    prec, rec = tp / max(thr_p.sum(), 1), tp / max((y == 1).sum(), 1)
    out = {f"{k}_raw": v for k, v in ek.metrics(y, g.p_raw.values).items() if k in ("roc_auc", "pr_auc", "brier", "ece")}
    out.update({f"{k}_cal": v for k, v in ek.metrics(y, g.p_cal.values).items() if k in ("brier", "ece")})
    out.update(roc_auc=out["roc_auc_raw"], pr_auc=out["pr_auc_raw"], precision=prec, recall=rec,
               f1=2 * prec * rec / max(prec + rec, 1e-9), n=len(g), prevalence=y.mean(),
               n_features=g.n_features.iloc[0],
               fit_s=g.groupby("fold").fit_s.first().sum(), pred_s=g.groupby("fold").pred_s.first().sum(),
               transform_s=g.groupby("fold").transform_s.first().sum())
    return pd.Series(out)


pooled = runs.groupby(KEYS).apply(agg).reset_index()
pooled.to_csv(RESULTS / "pooled_metrics.csv", index=False)

# per held-out course metrics (and macro averages)
def agg_mod(g):
    y = g.y.values
    return pd.Series({**{k: v for k, v in ek.metrics(y, g.p_raw.values).items() if k in ("roc_auc", "pr_auc")},
                      "brier_raw": ek.metrics(y, g.p_raw.values)["brier"],
                      "brier_cal": ek.metrics(y, g.p_cal.values)["brier"],
                      "ece_cal": ek.ece(y, g.p_cal.values), "ece_raw": ek.ece(y, g.p_raw.values),
                      "prevalence": y.mean(), "n": len(g)})

by_mod = runs[runs.rep != "prior"].groupby(KEYS + ["module"]).apply(agg_mod).reset_index()
by_mod.to_csv(RESULTS / "by_module_metrics.csv", index=False)

# gap = mixed - unseen on the same pooled test rows
piv = pooled.pivot_table(index=["d", "rep", "model"], columns="setting",
                         values=["roc_auc", "pr_auc", "brier_raw", "brier_cal", "ece_cal"])
gap = pd.DataFrame({
    "gap_roc_auc": piv["roc_auc"]["mixed"] - piv["roc_auc"]["unseen"],
    "gap_pr_auc": piv["pr_auc"]["mixed"] - piv["pr_auc"]["unseen"],
    "gap_brier_cal": piv["brier_cal"]["unseen"] - piv["brier_cal"]["mixed"],
    "mixed_roc": piv["roc_auc"]["mixed"], "unseen_roc": piv["roc_auc"]["unseen"],
    "mixed_pr": piv["pr_auc"]["mixed"], "unseen_pr": piv["pr_auc"]["unseen"],
    "mixed_brier": piv["brier_cal"]["mixed"], "unseen_brier": piv["brier_cal"]["unseen"],
}).reset_index()
gap.to_csv(RESULTS / "gap_table.csv", index=False)

# per-course gap (mixed performance on that course's rows minus unseen performance on the same course)
mm = by_mod.pivot_table(index=["d", "rep", "model", "module"], columns="setting", values=["roc_auc", "pr_auc"])
cgap = pd.DataFrame({"gap_roc_auc": mm["roc_auc"]["mixed"] - mm["roc_auc"]["unseen"],
                     "gap_pr_auc": mm["pr_auc"]["mixed"] - mm["pr_auc"]["unseen"],
                     "unseen_roc": mm["roc_auc"]["unseen"], "unseen_pr": mm["pr_auc"]["unseen"]}).reset_index()
cgap.to_csv(RESULTS / "course_gap.csv", index=False)

pd.set_option("display.width", 220)
print("\n== d=28 unseen, calibrated Brier / raw AUCs, best per rep (by PR-AUC) ==")
u = pooled[(pooled.d == 28) & (pooled.setting == "unseen")].sort_values("pr_auc", ascending=False)
print(u[["rep", "model", "n_features", "roc_auc", "pr_auc", "brier_raw", "brier_cal", "ece_cal", "f1"]].round(3).head(25).to_string(index=False))
