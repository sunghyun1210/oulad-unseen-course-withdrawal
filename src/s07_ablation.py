"""Step 5c: which feature families carry the signal? Fixed-parameter LR, per-course (macro) AUC."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import RESULTS  # noqa: E402
from features import A_COLS, A_COURSE, A_SUB, A_VLE, B_COLS, REG_COLS  # noqa: E402

SETS = {
    "registration": REG_COLS,
    "VLE": REG_COLS + A_VLE,
    "submission only": A_SUB,
    "VLE+submission (Lim operational)": REG_COLS + A_VLE + A_SUB,
    "A (+course schedule n_due/n_missed)": A_COLS,
    "B (course-relative)": B_COLS,
    "B without submission": [c for c in B_COLS if c not in ("rel_nsub_pct", "submitted_share", "late_share", "no_assessment_due")],
}
rows = []
for d in (14, 28, 56):
    meta, f, C = ek.load(d)
    y = meta.withdrawn.values
    for name, cols in SETS.items():
        X = f[cols].values.astype(float)
        for setting, splits in (("mixed", ek.mixed_splits(meta)), ("unseen", ek.unseen_splits(meta))):
            p = np.zeros(len(meta))
            for tr, te, _ in splits:
                a, b = ek._fill(X[tr], X[te])
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=500))
                p[te] = m.fit(a, y[tr]).predict_proba(b)[:, 1]
            per = {}
            for mod in sorted(meta.code_module.unique()):
                k = (meta.code_module == mod).values
                per[mod] = (roc_auc_score(y[k], p[k]), average_precision_score(y[k], p[k]))
            rows.append({"d": d, "features": name, "setting": setting,
                         "pooled_auc": roc_auc_score(y, p), "macro_auc": np.mean([v[0] for v in per.values()]),
                         "macro_pr": np.mean([v[1] for v in per.values()]),
                         **{f"auc_{k}": v[0] for k, v in per.items()}})
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "ablation_families.csv", index=False)
pd.set_option("display.width", 220)
print(res[res.d == 28].pivot_table(index="features", columns="setting", values=["macro_auc", "pooled_auc"]).round(3))
print(res[(res.d == 28) & (res.setting == "unseen")].set_index("features")[[c for c in res.columns if c.startswith("auc_")]].round(3))
