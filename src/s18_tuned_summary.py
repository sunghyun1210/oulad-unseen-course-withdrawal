"""Step 12c: compare the enlarged tuning budget (LGBM 25, RF 12 configs) with the original budget (LGBM 4, RF 3), seed 42."""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS  # noqa: E402

t = pd.concat([pd.read_parquet(p) for p in sorted((CACHE / "ext").glob("tuned_*.parquet"))], ignore_index=True)
old = pd.read_parquet(CACHE / "all_runs.parquet", columns=["d", "setting", "rep", "model", "eid", "module", "y", "p_raw"])
old = old[old.rep.isin(["A", "B"]) & old.model.isin(["LR", "LGBM", "RF"])]


def macro(df):
    return np.mean([roc_auc_score(g.y, g.p_raw) for _, g in df.groupby("module") if g.y.nunique() == 2])


rows = []
for name, df in (("large_budget", t), ("original_budget", old)):
    for (d, s, rep, model), g in df.groupby(["d", "setting", "rep", "model"]):
        rows.append({"budget": name, "d": d, "setting": s, "rep": rep, "model": model, "macro_auc": macro(g)})
r = pd.DataFrame(rows)
w = r.pivot_table(index=["d", "rep", "model", "budget"], columns="setting", values="macro_auc").reset_index()
w["gap"] = w.mixed - w.unseen
w.to_csv(RESULTS / "ext_tuned_summary.csv", index=False)
pd.set_option("display.width", 220)
print("=== macro AUC unseen / gap: original vs large budget ===")
print(w.pivot_table(index=["d", "rep", "model"], columns="budget", values=["unseen", "gap"]).round(3).to_string())
u = w.pivot_table(index=["d", "model", "budget"], columns="rep", values="unseen").reset_index()
u["B-A"] = u.B - u.A
u["AB-B"] = u.AB - u.B if "AB" in u else np.nan
print("\n=== unseen, large budget: A, B, AB and B-A ===")
print(u[u.budget == "large_budget"].round(3).to_string(index=False))
print("\n=== best model per cutoff (unseen macro AUC, B), large budget ===")
print(u[u.budget == "large_budget"].pivot_table(index="d", columns="model", values="B").round(3))
