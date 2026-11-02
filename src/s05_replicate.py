"""Step 5a: replicate Lim (2026) at day 28: target Fail|Withdrawn, fixed L2 logistic regression,
student-disjoint 5-fold (mixed) vs leave-one-module-out with learner removal (unseen)."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import RESULTS, SEED  # noqa: E402
from features import A_SUB, A_VLE, REG_COLS  # noqa: E402

d = 28
meta, f, C = ek.load(d)
y = meta.fail_or_wd.values
SETS = {"registration": REG_COLS, "VLE": REG_COLS + A_VLE, "operational": REG_COLS + A_VLE + A_SUB}


def fit_pred(X, tr, te, groups):
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
    Xtr, Xte = ek._fill(X[tr], X[te])
    # Platt calibrator learned from student-grouped 4-fold OOF predictions inside the training rows
    oof = np.zeros(len(tr))
    for a, b in StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(Xtr, y[tr], groups=groups[tr]):
        oof[b] = mk().fit(Xtr[a], y[tr][a]).predict_proba(Xtr[b])[:, 1]
    cal = ek.platt(oof, y[tr])
    p = mk().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    return cal(p)


rows = []
for name, cols in SETS.items():
    X = f[cols].values.astype(float)
    for setting, splits in (("mixed", ek.mixed_splits(meta)), ("unseen", ek.unseen_splits(meta))):
        p = np.zeros(len(meta))
        per_mod = {}
        for tr, te, nm in splits:
            p[te] = fit_pred(X, tr, te, meta.id_student.values)
        m = ek.metrics(y, p)
        rows.append({"features": name, "setting": setting, "n": len(y), **m})
        if setting == "unseen" and name == "operational":
            for mod in sorted(meta.code_module.unique()):
                mk_ = (meta.code_module == mod).values
                per_mod[mod] = ek.metrics(y[mk_], p[mk_])
            pd.DataFrame(per_mod).T.round(3).to_csv(RESULTS / "replication_per_module_op.csv")
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "replication_lim.csv", index=False)
print(res.round(3).to_string(index=False))
print("\nLim reported (day 28, operational, logistic): mixed AUROC 0.716 AUPRC 0.673 Brier 0.211 ECE 0.017;"
      " unseen AUROC 0.661 AUPRC 0.594 Brier 0.237 ECE 0.071")
print("Lim VLE-only unseen: AUROC 0.660 AUPRC 0.604 Brier 0.230 ECE 0.044; registration: 0.551/0.507/0.243/0.015")
