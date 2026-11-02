"""Step 4: run every (cutoff, setting, fold) job in parallel and store predictions + run info.

usage: python s04_run.py <d> [<d> ...] [--workers N]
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

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE  # noqa: E402
import evalkit as ek  # noqa: E402

RUNS = CACHE / "runs"
RUNS.mkdir(exist_ok=True)


def job(d, setting, fold_i):
    out = RUNS / f"d{d}_{setting}_{fold_i}.parquet"
    if out.exists():
        return str(out), 0.0
    t0 = time.time()
    meta, f, C = ek.load(d)
    splits = ek.mixed_splits(meta) if setting == "mixed" else ek.unseen_splits(meta)
    tr, te, fold_name = splits[fold_i]
    y = meta.withdrawn.values
    ytr, yte = y[tr], y[te]
    inner = {"module": meta.code_module.values[tr], "student": meta.id_student.values[tr]}
    reps = ek.representations(f, C, meta, tr, te)
    rows = []

    def add(rep, model, p_raw, p_cal, thr, info, nfeat, fit_extra):
        m = meta.iloc[te]
        rows.append(pd.DataFrame({
            "d": d, "setting": setting, "fold": fold_name, "rep": rep, "model": model,
            "eid": m.eid.values, "module": m.code_module.values, "y": yte,
            "p_raw": p_raw.astype("float32"), "p_cal": p_cal.astype("float32"), "thr": thr,
            "n_features": nfeat, "n_train": len(tr), "transform_s": fit_extra, **info}))

    # baseline: course prior (module rate in mixed; global training rate for an unseen course)
    if setting == "mixed":
        rate = pd.Series(ytr).groupby(meta.code_module.values[tr]).mean()
        p = meta.code_module.iloc[te].map(rate).values
    else:
        p = np.full(len(te), ytr.mean())
    add("prior", "prior", p, p, 0.5, dict(params="", fit_s=0.0, pred_s=0.0, inner_ap=np.nan), 0, 0.0)

    for rep, (Xtr, Xte, tsec) in reps.items():
        models = ["LR", "LGBM"] + (["RF"] if rep in ek.RF_REPS else [])
        if rep in ("clicks_only", "reg_only"):
            models = ["LR"]
        for model in models:
            try:
                _t = time.time()
                p_raw, p_cal, thr, info = ek.tune_fit_predict(model, Xtr, ytr, inner, Xte, setting)
                add(rep, model, p_raw, p_cal, thr, info, Xtr.shape[1], tsec)
                print(f"  [{d} {setting} {fold_name}] {rep}/{model} {time.time()-_t:.0f}s", flush=True)
            except Exception:
                print("FAILED", d, setting, fold_name, rep, model, traceback.format_exc()[-400:], flush=True)
    pd.concat(rows).to_parquet(out)
    return str(out), time.time() - t0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 30
    if "--workers" in sys.argv:
        args = [a for a in args if a != sys.argv[sys.argv.index("--workers") + 1]]
    cuts = [int(a) for a in args]
    jobs = [(d, s, i) for d in cuts for s, n in (("mixed", 5), ("unseen", 7)) for i in range(n)]
    print(len(jobs), "jobs", flush=True)
    t = time.time()
    for res in Parallel(n_jobs=workers, return_as="generator_unordered")(delayed(job)(*j) for j in jobs):
        print(f"done {res[0].split(os.sep)[-1]} in {res[1]:.0f}s (elapsed {time.time()-t:.0f}s)", flush=True)
