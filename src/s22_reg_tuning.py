"""Step 22: can different tuning make the tree models win?  (sensitivity analysis, not a leaderboard hunt)

The main run searched a small grid.  Here the search space is moved toward strongly regularised models, which is where the
capacity sweep (results/ext_regular_summary.csv) says transfer is better:
  LGBM_reg : num_leaves 3-8, min_child_samples 100-600, reg_lambda 1-100, learning_rate 0.03-0.1, 100-400 trees, 25 configs
  RF_reg   : max_depth 3-6, min_samples_leaf 50-400, 12 configs
  LR_fine  : C on a 9-point log grid 1e-4 ... 10
Same protocol as the main run: tuned on training courses only (inner folds = whole courses for unseen), Platt calibration.
Cutoffs d = 28, 56; representations A and B; mixed split and unseen courses; seed 42.

usage: python s22_reg_tuning.py [--workers N]
outputs: results/ext_reg_tuning_summary.csv, cache/ext/regtune_*.parquet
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
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import CACHE, RESULTS  # noqa: E402
from features import A_COLS, B_COLS  # noqa: E402

EXT = CACHE / "ext"
EXT.mkdir(exist_ok=True)
TRIALS = {"LR": None, "LGBM": 25, "RF": 12}
NAMES = {"LR": "LR_fine", "LGBM": "LGBM_reg", "RF": "RF_reg"}


def grid_reg(model, rng, n_trials):
    if model == "LR":
        return [{"C": c} for c in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1.0, 10.0)]
    if model == "RF":
        sp = dict(max_depth=[3, 4, 6], min_samples_leaf=[50, 100, 200, 400])
    else:
        sp = dict(num_leaves=[3, 5, 8], learning_rate=[0.03, 0.05, 0.1], n_estimators=[100, 200, 400],
                  min_child_samples=[100, 300, 600], colsample_bytree=[0.5, 0.8], subsample=[0.8], subsample_freq=[1],
                  reg_lambda=[1.0, 10.0, 100.0])
    return [{k: v[rng.integers(len(v))] for k, v in sp.items()} for _ in range(n_trials)]


def job(d, setting, fold_i):
    out = EXT / f"regtune_d{d}_{setting}_{fold_i}.parquet"
    if out.exists():
        return out.name
    ek._grid = grid_reg  # this process only
    meta, f, C = ek.load(d)
    tr, te, fold = (ek.mixed_splits(meta) if setting == "mixed" else ek.unseen_splits(meta))[fold_i]
    y = meta.withdrawn.values
    inner = {"module": meta.code_module.values[tr], "student": meta.id_student.values[tr]}
    rows = []
    for rep, cols in (("A", A_COLS), ("B", B_COLS)):
        Xtr, Xte = ek._fill(f[cols].values[tr].astype(float), f[cols].values[te].astype(float))
        for model in ("LR", "LGBM", "RF"):
            p_raw, p_cal, thr, info = ek.tune_fit_predict(model, Xtr, y[tr], inner, Xte, setting, n_trials=TRIALS[model])
            m = meta.iloc[te]
            rows.append(pd.DataFrame({"d": d, "setting": setting, "fold": fold, "rep": rep, "model": NAMES[model], "eid": m.eid.values,
                                      "module": m.code_module.values, "y": y[te], "p_raw": p_raw.astype("float32"),
                                      "params": info["params"]}))
    pd.concat(rows).to_parquet(out)
    return out.name


if __name__ == "__main__":
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 24
    jobs = [(d, s, i) for d in (28, 56) for s, n in (("mixed", 5), ("unseen", 7)) for i in range(n)]

    def safe(*a):
        try:
            return job(*a)
        except Exception:
            print("FAILED", a, traceback.format_exc()[-600:], flush=True)
            return "failed"

    t = time.time()
    for k, res in enumerate(Parallel(n_jobs=workers, return_as="generator_unordered")(delayed(safe)(*j) for j in jobs), 1):
        print(f"[{k}/{len(jobs)}] {res} ({time.time()-t:.0f}s)", flush=True)

    allr = pd.concat([pd.read_parquet(p) for p in sorted(EXT.glob("regtune_*.parquet"))], ignore_index=True)
    rows = []
    for (d, setting, rep, model), g in allr.groupby(["d", "setting", "rep", "model"]):
        rows.append({"d": d, "setting": setting, "rep": rep, "model": model,
                     "macro_auc": np.mean([roc_auc_score(gg.y, gg.p_raw) for _, gg in g.groupby("module") if gg.y.nunique() == 2])})
    s = pd.DataFrame(rows).pivot_table(index=["d", "rep", "model"], columns="setting", values="macro_auc").reset_index()
    s["gap"] = s.mixed - s.unseen
    # the original-budget results for comparison (seed 42 main run, same macro AUC)
    base = pd.read_parquet(CACHE / "all_runs.parquet", columns=["d", "setting", "rep", "model", "module", "y", "p_raw"])
    base = base[base.d.isin([28, 56]) & base.rep.isin(["A", "B"]) & base.model.isin(["LR", "LGBM", "RF"])]
    rows = [{"d": d, "setting": st, "rep": rp, "model": md + "_main",
             "macro_auc": np.mean([roc_auc_score(gg.y, gg.p_raw) for _, gg in g.groupby("module") if gg.y.nunique() == 2])}
            for (d, st, rp, md), g in base.groupby(["d", "setting", "rep", "model"])]
    b = pd.DataFrame(rows).pivot_table(index=["d", "rep", "model"], columns="setting", values="macro_auc").reset_index()
    b["gap"] = b.mixed - b.unseen
    out = pd.concat([s, b]).sort_values(["d", "rep", "model"])
    out.to_csv(RESULTS / "ext_reg_tuning_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
