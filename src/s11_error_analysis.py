"""Step 8: error analysis of held-out courses (d=28, LR, B vs A): who is missed, how early do leavers get flagged."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, KEY, RESULTS  # noqa: E402

pd.set_option("display.width", 220)
d = 28
meta = pd.read_parquet(CACHE / f"meta_d{d}.parquet")
f = pd.read_parquet(CACHE / f"feat_d{d}.parquet")
enr = pd.read_parquet(CACHE / "enrollments.parquet")[KEY + ["date_unregistration", "highest_education", "age_band"]]
meta = meta.merge(enr, on=KEY, how="left")
runs = pd.read_parquet(CACHE / "all_runs.parquet", columns=["d", "setting", "rep", "model", "eid", "module", "y", "p_raw", "p_cal"])
sel = runs[(runs.d == d) & (runs.setting == "unseen") & (runs.model == "LR") & runs.rep.isin(["A", "B"])]


def lift_at(y, p, frac):
    k = max(int(len(y) * frac), 1)
    top = np.argsort(-p)[:k]
    return y[top].mean() / y.mean(), y[top].sum() / y.sum()


rows = []
for rep in ("A", "B"):
    for mod in sorted(meta.code_module.unique()):
        s = sel[(sel.rep == rep) & (sel.module == mod)]
        y, p = s.y.values, s.p_raw.values
        l10, r10 = lift_at(y, p, 0.10)
        l20, r20 = lift_at(y, p, 0.20)
        rows.append({"rep": rep, "module": mod, "n": len(s), "base_rate": y.mean(), "mean_pred_cal": s.p_cal.mean(),
                     "auc": roc_auc_score(y, p), "lift_top10": l10, "recall_top20": r20, "lift_top20": l20})
t1 = pd.DataFrame(rows)
t1.to_csv(RESULTS / "error_course_table.csv", index=False)
print(t1.round(3).to_string(index=False))

# how early do leavers get flagged?  AUC for "leaves within h days after d" vs everyone who stays
m = meta.set_index("eid")
rows = []
for rep in ("A", "B"):
    for mod in sorted(meta.code_module.unique()):
        s = sel[(sel.rep == rep) & (sel.module == mod)].set_index("eid")
        days_after = (m.loc[s.index, "date_unregistration"] - d).values
        stay = s.y.values == 0
        for h, lab in ((14, "leaves in 1-14 d"), (42, "leaves in 15-42 d"), (10_000, "leaves later")):
            lo = {14: 0, 42: 14, 10_000: 42}[h]
            leave = (s.y.values == 1) & (days_after > lo) & (days_after <= h)
            if leave.sum() < 20:
                continue
            k = leave | stay
            rows.append({"rep": rep, "module": mod, "horizon": lab, "n_leavers": int(leave.sum()),
                         "auc_vs_stayers": roc_auc_score(leave[k].astype(int), s.p_raw.values[k])})
t2 = pd.DataFrame(rows)
t2.to_csv(RESULTS / "error_horizon_table.csv", index=False)
print(t2[t2.rep == "B"].pivot(index="module", columns="horizon", values="auc_vs_stayers").round(3))

# who does the model miss in GGG?  compare leavers flagged vs missed (top 20% = flagged)
g = sel[(sel.rep == "B") & (sel.module == "GGG")].set_index("eid")
g["flag"] = g.p_raw >= g.p_raw.quantile(0.8)
feat = f.loc[g.index]
cols = ["log_total_clicks", "log_clicks_last7", "active_days", "n_types_used", "date_registration", "studied_credits", "num_of_prev_attempts"]
prof = pd.DataFrame({
    "leavers_missed": feat[(g.y == 1) & ~g.flag][cols].mean(),
    "leavers_flagged": feat[(g.y == 1) & g.flag][cols].mean(),
    "stayers": feat[g.y == 0][cols].mean()}).T
prof["n"] = [int(((g.y == 1) & ~g.flag).sum()), int(((g.y == 1) & g.flag).sum()), int((g.y == 0).sum())]
prof.to_csv(RESULTS / "error_ggg_profile.csv")
print("\nGGG (B, LR, top-20% flagged):")
print(prof.round(2).to_string())
act0 = (feat.log_total_clicks < 1)
print("GGG share with almost no clicks by day 28:", round(act0.mean(), 3), " withdrawal rate among them:", round(g.y[act0.values].mean(), 3),
      "vs others:", round(g.y[~act0.values].mean(), 3))

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, mod in zip(axs, ("GGG", "CCC")):
    s = sel[(sel.rep == "B") & (sel.module == mod)]
    ax.hist(s[s.y == 0].p_raw, bins=40, alpha=0.6, density=True, label="stayed")
    ax.hist(s[s.y == 1].p_raw, bins=40, alpha=0.6, density=True, label="withdrew")
    ax.set_title(f"{mod}: score distribution (B, LR, d=28)")
    ax.set_xlabel("predicted risk (uncalibrated)")
axs[0].legend()
fig.tight_layout()
fig.savefig(RESULTS / "figures" / "fig7_score_distributions.png", dpi=130)
