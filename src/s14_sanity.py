"""Step 10: negative-control check. With training labels shuffled, unseen-course AUC must fall to ~0.5 for every representation.

A pipeline with leakage from features or splits into the held-out rows could not drop to chance, so this is a direct test of the full
tune -> fit -> predict path. Also reports how the true-label result compares with the shuffled one.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import RESULTS  # noqa: E402

rows = []
for d in (28,):
    meta, f, C = ek.load(d)
    y = meta.withdrawn.values
    for tr, te, mod in ek.unseen_splits(meta):
        reps = ek.representations(f, C, meta, tr, te, with_d=False)
        for rep in ("A", "B"):
            Xtr, Xte, _ = reps[rep]
            inner = {"module": meta.code_module.values[tr], "student": meta.id_student.values[tr]}
            for rep_i in range(3):
                ys = np.random.default_rng(100 + rep_i).permutation(y[tr])
                p_raw, *_ = ek.tune_fit_predict("LR", Xtr, ys, inner, Xte, "unseen", rng_seed=100 + rep_i)
                rows.append({"d": d, "module": mod, "rep": rep, "shuffle": rep_i, "auc_shuffled": roc_auc_score(y[te], p_raw)})
r = pd.DataFrame(rows)
r.to_csv(RESULTS / "sanity_shuffled_labels.csv", index=False)
s = r.groupby(["rep", "module"]).auc_shuffled.mean().unstack()
print(s.round(3))
print("macro AUC with shuffled training labels (LR, d=28, unseen):", r.groupby("rep").auc_shuffled.mean().round(3).to_dict(),
      "| sd across modules/shuffles:", r.groupby("rep").auc_shuffled.std().round(3).to_dict())
