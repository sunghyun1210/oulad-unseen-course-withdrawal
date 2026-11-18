"""Step 13: LDA (one component) as a reference point next to A, B, PCA and PPCA (macro AUC, seed 42)."""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS  # noqa: E402

pd.set_option("display.width", 220)
t = pd.concat([pd.read_parquet(p) for p in sorted((CACHE / "ext").glob("lda_*.parquet"))], ignore_index=True)
rows = []
for (d, st, rep, model), g in t.groupby(["d", "setting", "rep", "model"]):
    rows.append({"d": d, "setting": st, "rep": rep, "model": model,
                 "macro_auc": np.mean([roc_auc_score(x.y, x.p_raw) for _, x in g.groupby("module") if x.y.nunique() == 2]),
                 "lda_fit_s_total": g.groupby("fold").lda_fit_s.first().sum()})
lda = pd.DataFrame(rows)
lda.to_csv(RESULTS / "ext_lda_summary.csv", index=False)

m = pd.read_csv(RESULTS / "macro_metrics.csv")
ref = m[m.rep.isin(["A", "B", "C", "D_pca_k50", "D_ppca_k50"]) & m.model.isin(["LR", "LGBM"])][["d", "setting", "rep", "model", "roc_auc"]].rename(columns={"roc_auc": "macro_auc"})
allr = pd.concat([ref, lda[["d", "setting", "rep", "model", "macro_auc"]]])
u = allr[allr.setting == "unseen"].pivot_table(index=["model", "rep"], columns="d", values="macro_auc").round(3)
print("=== unseen-course macro AUC (seed 42) ===")
print(u.to_string())
w = allr.pivot_table(index=["d", "model", "rep"], columns="setting", values="macro_auc")
w["gap"] = (w.mixed - w.unseen).round(3)
print("\n=== mixed - unseen gap for the LDA variants ===")
print(w[w.index.get_level_values("rep").str.contains("lda")].round(3).to_string())
print("\nLDA fit time summed over folds (s):")
print(lda[lda.setting == "unseen"].groupby(["d", "rep"]).lda_fit_s_total.first().round(1).unstack())
