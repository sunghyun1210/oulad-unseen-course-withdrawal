"""Step 11: (a) larger tuning budget on A, B and the union A+B; (b) one-feature-at-a-time analysis around B.

usage: python s15_more_tuning.py <tuned|ablate> [--workers N]
  tuned  : LR (full grid), LightGBM (25 configs), RF (12 configs) on A, B, AB at d = 0,14,28,56, mixed + unseen, seed 42
  ablate : unseen only, d = 28 and 56. Base = B. drop-one removes a B feature; add-one adds an A-only feature to B.
           Models: tuned LR and a fixed mid-size LightGBM (so variants differ only in the feature set).
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import sys
import time
import traceback

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import CACHE  # noqa: E402
from features import A_COLS, B_COLS  # noqa: E402

EXT = CACHE / "ext"
EXT.mkdir(exist_ok=True)
AB_COLS = list(dict.fromkeys(A_COLS + B_COLS))
A_ONLY = [c for c in A_COLS if c not in B_COLS]
TRIALS = {"LR": None, "LGBM": 25, "RF": 12}


def tuned_job(d, setting, fold_i):
    out = EXT / f"tuned_d{d}_{setting}_{fold_i}.parquet"
    if out.exists():
        return out.name
    meta, f, C = ek.load(d)
    splits = ek.mixed_splits(meta) if setting == "mixed" else ek.unseen_splits(meta)
    tr, te, fold = splits[fold_i]
    y = meta.withdrawn.values
    inner = {"module": meta.code_module.values[tr], "student": meta.id_student.values[tr]}
    rows = []
    for rep, cols in (("A", A_COLS), ("B", B_COLS), ("AB", AB_COLS)):
        Xtr, Xte = ek._fill(f[cols].values[tr].astype(float), f[cols].values[te].astype(float))
        for model in ("LR", "LGBM", "RF"):
            p_raw, p_cal, *_ = ek.tune_fit_predict(model, Xtr, y[tr], inner, Xte, setting, n_trials=TRIALS[model])
            m = meta.iloc[te]
            rows.append(pd.DataFrame({"d": d, "setting": setting, "fold": fold, "rep": rep, "model": model, "eid": m.eid.values,
                                      "module": m.code_module.values, "pres": m.pres.values, "y": y[te],
                                      "p_raw": p_raw.astype("float32"), "p_cal": p_cal.astype("float32")}))
    pd.concat(rows).to_parquet(out)
    return out.name


def ablate_job(d, fold_i):
    out = EXT / f"ablate_d{d}_{fold_i}.parquet"
    if out.exists():
        return out.name
    meta, f, C = ek.load(d)
    tr, te, mod = ek.unseen_splits(meta)[fold_i]
    y = meta.withdrawn.values
    inner = {"module": meta.code_module.values[tr], "student": meta.id_student.values[tr]}
    spw = (y[tr] == 0).sum() / (y[tr] == 1).sum()
    variants = [("base", "B", B_COLS)]
    variants += [("drop", c, [x for x in B_COLS if x != c]) for c in B_COLS]
    variants += [("add", c, B_COLS + [c]) for c in A_ONLY]
    variants += [("full", "A", A_COLS), ("full", "AB", AB_COLS)]
    rows = []
    for kind, name, cols in variants:
        Xtr, Xte = ek._fill(f[cols].values[tr].astype(float), f[cols].values[te].astype(float))
        p_lr = ek.tune_fit_predict("LR", Xtr, y[tr], inner, Xte, "unseen")[0]
        g = LGBMClassifier(num_leaves=15, n_estimators=200, learning_rate=0.05, min_child_samples=50, colsample_bytree=0.8,
                           subsample=0.8, subsample_freq=1, scale_pos_weight=spw, n_jobs=1, random_state=42, verbose=-1).fit(Xtr, y[tr])
        p_gb = g.predict_proba(Xte)[:, 1]
        for model, p in (("LR", p_lr), ("LGBM_mid", p_gb)):
            rows.append({"d": d, "module": mod, "kind": kind, "variant": name, "model": model, "auc": roc_auc_score(y[te], p)})
    pd.DataFrame(rows).to_parquet(out)
    return out.name


if __name__ == "__main__":
    mode = sys.argv[1]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 30
    if mode == "tuned":
        jobs = [(d, s, i) for d in (0, 14, 28, 56) for s, n in (("mixed", 5), ("unseen", 7)) for i in range(n)]
        fn = tuned_job
    else:
        jobs = [(d, i) for d in (28, 56) for i in range(7)]
        fn = ablate_job

    def safe(*a):
        try:
            return fn(*a)
        except Exception:
            print("FAILED", a, traceback.format_exc()[-500:], flush=True)
            return "failed"

    print(mode, len(jobs), "jobs", flush=True)
    t = time.time()
    for k, res in enumerate(Parallel(n_jobs=workers, return_as="generator_unordered")(delayed(safe)(*j) for j in jobs), 1):
        print(f"[{k}/{len(jobs)}] {res} (elapsed {time.time()-t:.0f}s)", flush=True)
