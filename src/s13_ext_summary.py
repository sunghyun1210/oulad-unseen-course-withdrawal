"""Step 9b: summarise the robustness extensions written by s12 (seed repeats, capacity sweep, past-only training)."""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS  # noqa: E402

pd.set_option("display.width", 220)
EXT = CACHE / "ext"


def macro_auc(df):
    return np.mean([roc_auc_score(g.y, g.p_raw) for _, g in df.groupby("module") if g.y.nunique() == 2])


def read(prefix):
    return pd.concat([pd.read_parquet(p) for p in sorted(EXT.glob(f"{prefix}_*.parquet"))], ignore_index=True)


# ---------------------------------------------------------------- seeds (+ the original seed-42 run, + d = 7, 42)
s = read("seeds")
base = pd.read_parquet(CACHE / "all_runs.parquet", columns=["d", "setting", "fold", "rep", "model", "eid", "module", "y", "p_raw", "p_cal"])
base = base[base.rep.isin(["A", "B"]) & base.model.isin(["LR", "LGBM", "RF"])].assign(seed=42)
s = pd.concat([s.drop(columns="pres"), base], ignore_index=True).drop_duplicates(["d", "setting", "seed", "rep", "model", "eid"])
rows = []
for (d, setting, seed, rep, model), g in s.groupby(["d", "setting", "seed", "rep", "model"]):
    rows.append({"d": d, "setting": setting, "seed": seed, "rep": rep, "model": model, "macro_auc": macro_auc(g), "n": len(g)})
per_seed = pd.DataFrame(rows)
per_seed.to_csv(RESULTS / "ext_seeds_per_seed.csv", index=False)
w = per_seed.pivot_table(index=["d", "rep", "model", "seed"], columns="setting", values="macro_auc").reset_index()
w["gap"] = w.mixed - w.unseen
g1 = w.groupby(["d", "rep", "model"]).agg(n_seeds=("seed", "nunique"), unseen_mean=("unseen", "mean"), unseen_sd=("unseen", "std"),
                                         mixed_mean=("mixed", "mean"), gap_mean=("gap", "mean"), gap_sd=("gap", "std")).reset_index()
g1.to_csv(RESULTS / "ext_seeds_summary.csv", index=False)
print("=== seed repeats: macro AUC (mean/sd over seeds) and mixed-unseen gap ===")
print(g1.round(3).to_string(index=False))

u = w.pivot_table(index=["d", "model", "seed"], columns="rep", values="unseen").reset_index()
u["B_minus_A"] = u.B - u.A
g2 = u.groupby(["d", "model"]).agg(n_seeds=("seed", "nunique"), mean=("B_minus_A", "mean"), sd=("B_minus_A", "std"),
                                   min=("B_minus_A", "min"), max=("B_minus_A", "max"),
                                   seeds_B_wins=("B_minus_A", lambda x: int((x > 0).sum()))).reset_index()
g2.to_csv(RESULTS / "ext_seeds_B_minus_A.csv", index=False)
print("\n=== unseen-course B - A macro AUC across seeds ===")
print(g2.round(3).to_string(index=False))

# new cutoffs: baselines
nb = s[s.d.isin([7, 42]) & (s.seed == 42)]
print("\n=== d = 7, 42 seed 42, unseen macro AUC incl. baselines ===")
print(pd.DataFrame([{"d": d, "rep": r, "model": m, "unseen": macro_auc(g)} for (d, setting, r, m), g in
                    nb.groupby(["d", "setting", "rep", "model"]) if setting == "unseen"]).round(3).to_string(index=False))

# ---------------------------------------------------------------- capacity sweep
r = read("regular")
rows = []
for (d, setting, rep, model), g in r.groupby(["d", "setting", "rep", "model"]):
    rows.append({"d": d, "setting": setting, "rep": rep, "model": model, "macro_auc": macro_auc(g)})
rg = pd.DataFrame(rows).pivot_table(index=["d", "rep", "model"], columns="setting", values="macro_auc").reset_index()
rg["gap"] = rg.mixed - rg.unseen
rg.to_csv(RESULTS / "ext_regular_summary.csv", index=False)
print("\n=== capacity sweep (fixed, untuned): macro AUC and gap ===")
print(rg.round(3).to_string(index=False))

# ---------------------------------------------------------------- past-only training
t = read("temporal")
rows = []
for (d, rep, model, fold), g in t.groupby(["d", "rep", "model", "fold"]):
    a, b = g[g.setting == "past_only"], g[g.setting == "loco_same_rows"]
    if a.y.nunique() < 2:
        continue
    rows.append({"d": d, "rep": rep, "model": model, "fold": fold, "n_test": len(a), "n_train_past": int(a.n_train.iloc[0]),
                 "n_train_loco": int(b.n_train.iloc[0]), "auc_past_only": roc_auc_score(a.y, a.p_raw),
                 "auc_loco": roc_auc_score(b.y, b.p_raw)})
tp = pd.DataFrame(rows)
tp["diff_loco_minus_past"] = tp.auc_loco - tp.auc_past_only
tp.to_csv(RESULTS / "ext_temporal_folds.csv", index=False)
ts = tp.groupby(["d", "rep", "model"]).agg(n_folds=("fold", "count"), auc_past_only=("auc_past_only", "mean"), auc_loco=("auc_loco", "mean"),
                                           diff=("diff_loco_minus_past", "mean"),
                                           folds_past_lower=("diff_loco_minus_past", lambda x: int((x > 0).sum()))).reset_index()
ts.to_csv(RESULTS / "ext_temporal_summary.csv", index=False)
print("\n=== past-only vs leave-one-course-out on identical test rows (mean over folds) ===")
print(ts.round(3).to_string(index=False))

# ---------------------------------------------------------------- figure: seed robustness
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for model, c in (("LR", "#1f77b4"), ("LGBM", "#d62728"), ("RF", "#2ca02c")):
    x = u[u.model == model].groupby("d").B_minus_A.agg(["mean", "min", "max"])
    axs[0].errorbar(x.index, x["mean"], yerr=[x["mean"] - x["min"], x["max"] - x["mean"]], marker="o", color=c, label=model, capsize=3)
    y = w[(w.model == model) & (w.rep == "B")].groupby("d").gap.agg(["mean", "min", "max"])
    axs[1].errorbar(y.index, y["mean"], yerr=[y["mean"] - y["min"], y["max"] - y["mean"]], marker="s", color=c, label=model, capsize=3)
axs[0].axhline(0, color="k", lw=0.6, ls=":")
axs[0].set_title("B - A, unseen courses (mean, min-max over 5 seeds)")
axs[1].set_title("B: mixed - unseen gap (mean, min-max over 5 seeds)")
for a in axs:
    a.set_xlabel("cutoff d (days)")
axs[0].set_ylabel("per-course mean AUC difference")
axs[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(RESULTS / "figures" / "fig8_seed_robustness.png", dpi=130)

# ---------------------------------------------------------------- compression: seeds 1-3 plus the original seed 42
if list(EXT.glob("compress_*.parquet")):
    cp = read("compress").drop(columns="pres")
    b2 = pd.read_parquet(CACHE / "all_runs.parquet", columns=["d", "setting", "fold", "rep", "model", "eid", "module", "y", "p_raw", "p_cal"])
    b2 = b2[b2.rep.isin(["C", "D_pca_k50", "D_ppca_k50"]) & b2.model.isin(["LR", "LGBM"]) & b2.d.isin([14, 28, 56])].assign(seed=42)
    cp = pd.concat([cp, b2], ignore_index=True)
    rows = [{"d": d, "setting": st, "seed": sd, "rep": rp, "model": md, "macro_auc": macro_auc(g), "n": len(g)}
            for (d, st, sd, rp, md), g in cp.groupby(["d", "setting", "seed", "rep", "model"])]
    cps = pd.DataFrame(rows)
    cps.to_csv(RESULTS / "ext_compress_per_seed.csv", index=False)
    au = per_seed[(per_seed.setting == "unseen") & per_seed.rep.isin(["A", "B"]) & per_seed.model.isin(["LR", "LGBM"])]
    both = pd.concat([cps[cps.setting == "unseen"], au]).pivot_table(index=["d", "model", "seed"], columns="rep", values="macro_auc").reset_index()
    for r_ in ("C", "D_pca_k50", "D_ppca_k50"):
        both[f"{r_} - A"] = both[r_] - both["A"]
    g3 = both.groupby(["d", "model"]).agg(n_seeds=("seed", "nunique"), **{f"{r_} - A (mean)": (f"{r_} - A", "mean") for r_ in ("C", "D_pca_k50", "D_ppca_k50")},
                                          worst_D_ppca_minus_A=("D_ppca_k50 - A", "max")).reset_index()
    g3.to_csv(RESULTS / "ext_compress_summary.csv", index=False)
    print("\n=== compression vs A on unseen courses, over seeds (worst = least negative seed for PPCA k=50) ===")
    print(g3.round(3).to_string(index=False))
