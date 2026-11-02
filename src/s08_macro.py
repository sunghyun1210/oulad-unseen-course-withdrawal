"""Step 5d: per-course (macro) metrics, gaps, and student-cluster bootstrap CIs for key contrasts."""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS  # noqa: E402

pd.set_option("display.width", 220)
bm = pd.read_csv(RESULTS / "by_module_metrics.csv")
macro = bm.groupby(["d", "setting", "rep", "model"])[["roc_auc", "pr_auc", "brier_cal", "ece_cal"]].mean().reset_index()
macro.to_csv(RESULTS / "macro_metrics.csv", index=False)
w = macro.pivot_table(index=["d", "rep", "model"], columns="setting", values=["roc_auc", "pr_auc"])
gap = pd.DataFrame({"macro_auc_mixed": w["roc_auc"]["mixed"], "macro_auc_unseen": w["roc_auc"]["unseen"],
                    "macro_auc_gap": w["roc_auc"]["mixed"] - w["roc_auc"]["unseen"],
                    "macro_pr_mixed": w["pr_auc"]["mixed"], "macro_pr_unseen": w["pr_auc"]["unseen"],
                    "macro_pr_gap": w["pr_auc"]["mixed"] - w["pr_auc"]["unseen"]}).reset_index()
gap.to_csv(RESULTS / "macro_gap.csv", index=False)

for d in (0, 14, 28, 56):
    g = gap[(gap.d == d) & gap.rep.isin(["A", "B", "C", "D_pca_k50", "D_ppca_k50", "D_pca_v90", "clicks_only", "reg_only"])]
    print(f"\n=== d={d}: macro (per-course mean) AUC / PR-AUC ===")
    print(g[["rep", "model", "macro_auc_mixed", "macro_auc_unseen", "macro_auc_gap", "macro_pr_mixed", "macro_pr_unseen"]].round(3).to_string(index=False))

# ---- student-cluster bootstrap on the unseen predictions -------------------------------
runs = pd.read_parquet(CACHE / "all_runs.parquet", columns=["d", "setting", "rep", "model", "eid", "module", "y", "p_raw"])
meta = {d: pd.read_parquet(CACHE / f"meta_d{d}.parquet") for d in (0, 14, 28, 56)}


def macro_auc_boot(preds_by_cfg, students, mods, y, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(students, return_inverse=True)
    idx_by_student = [np.where(inv == i)[0] for i in range(len(uniq))]
    out = {k: [] for k in preds_by_cfg}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ii = np.concatenate([idx_by_student[j] for j in pick])
        for k, p in preds_by_cfg.items():
            a = []
            for m in np.unique(mods):
                s = ii[mods[ii] == m]
                a.append(roc_auc_score(y[s], p[s]))
            out[k].append(np.mean(a))
    return {k: np.array(v) for k, v in out.items()}


def get(d, setting, rep, model):
    r = runs[(runs.d == d) & (runs.setting == setting) & (runs.rep == rep) & (runs.model == model)].sort_values("eid")
    return r.p_raw.values


rows = []
for d in (14, 28, 56):
    m = meta[d].sort_values("eid")
    y, mods, stu = m.withdrawn.values, m.code_module.values, m.id_student.values
    for model in ("LR", "LGBM"):
        for setting in ("unseen", "mixed"):
            cfg = {r: get(d, setting, r, model) for r in ("A", "B", "D_pca_k50", "D_ppca_k50", "C")}
            bs = macro_auc_boot(cfg, stu, mods, y)
            for a, b in (("B", "A"), ("D_ppca_k50", "D_pca_k50"), ("D_ppca_k50", "A"), ("B", "D_ppca_k50")):
                diff = bs[a] - bs[b]
                rows.append({"d": d, "model": model, "setting": setting, "contrast": f"{a} - {b}",
                             "mean_diff": diff.mean(), "lo": np.percentile(diff, 2.5), "hi": np.percentile(diff, 97.5)})
        # gap CI for A and B: (mixed - unseen) macro AUC
        for r in ("A", "B", "D_ppca_k50"):
            bu = macro_auc_boot({r: get(d, "unseen", r, model)}, stu, mods, y)[r]
            bmx = macro_auc_boot({r: get(d, "mixed", r, model)}, stu, mods, y)[r]
            diff = bmx - bu
            rows.append({"d": d, "model": model, "setting": "gap", "contrast": f"{r}: mixed - unseen",
                         "mean_diff": diff.mean(), "lo": np.percentile(diff, 2.5), "hi": np.percentile(diff, 97.5)})
ci = pd.DataFrame(rows)
ci.to_csv(RESULTS / "bootstrap_contrasts.csv", index=False)
print("\n=== student-cluster bootstrap (200 reps), macro AUC differences ===")
print(ci.round(3).to_string(index=False))
