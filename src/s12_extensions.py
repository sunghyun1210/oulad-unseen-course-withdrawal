"""Step 9: robustness extensions (A/B representations only, to keep compute modest).

  seeds    : repeat tuning + splits with several seeds (d = 0,14,28,56 and the new cutoffs 7, 42)
  regular  : fixed (untuned) LightGBM / RF capacity settings -> does the mixed-unseen gap grow with model capacity?
  temporal : past-only training (other courses, strictly earlier presentations) vs leave-one-course-out

usage: python s12_extensions.py <seeds|regular|temporal> [--workers N]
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
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import evalkit as ek  # noqa: E402
from common import CACHE  # noqa: E402

EXT = CACHE / "ext"
EXT.mkdir(exist_ok=True)
PRES_ORDER = {"2013B": 0, "2013J": 1, "2014B": 2, "2014J": 3}
SEEDS = [1, 2, 3, 4]
REG_CFG = {  # name -> (estimator factory)
    "LGBM_small": lambda spw, s: LGBMClassifier(num_leaves=4, n_estimators=100, learning_rate=0.05, min_child_samples=200,
                                                colsample_bytree=0.8, subsample=0.8, subsample_freq=1, scale_pos_weight=spw,
                                                n_jobs=1, random_state=s, verbose=-1),
    "LGBM_mid": lambda spw, s: LGBMClassifier(num_leaves=15, n_estimators=200, learning_rate=0.05, min_child_samples=50,
                                              colsample_bytree=0.8, subsample=0.8, subsample_freq=1, scale_pos_weight=spw,
                                              n_jobs=1, random_state=s, verbose=-1),
    "LGBM_big": lambda spw, s: LGBMClassifier(num_leaves=63, n_estimators=400, learning_rate=0.05, min_child_samples=10,
                                              colsample_bytree=0.8, subsample=0.8, subsample_freq=1, scale_pos_weight=spw,
                                              n_jobs=1, random_state=s, verbose=-1),
    "RF_shallow": lambda spw, s: RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=100, max_features="sqrt",
                                                        class_weight="balanced_subsample", n_jobs=1, random_state=s),
    "RF_deep": lambda spw, s: RandomForestClassifier(n_estimators=100, max_depth=None, min_samples_leaf=5, max_features="sqrt",
                                                     class_weight="balanced_subsample", n_jobs=1, random_state=s),
}


def _rows(meta, te, d, setting, fold, seed, rep, model, p_raw, p_cal=None):
    m = meta.iloc[te]
    return pd.DataFrame({"d": d, "setting": setting, "fold": fold, "seed": seed, "rep": rep, "model": model,
                         "eid": m.eid.values, "module": m.code_module.values, "pres": m.pres.values,
                         "y": m.withdrawn.values, "p_raw": p_raw.astype("float32"),
                         "p_cal": (p_raw if p_cal is None else p_cal).astype("float32")})


# ------------------------------------------------------------------------------ seeds
def seeds_job(d, setting, fold_i, seed):
    out = EXT / f"seeds_d{d}_{setting}_{fold_i}_s{seed}.parquet"
    if out.exists():
        return out.name
    meta, f, C = ek.load(d)
    splits = ek.mixed_splits(meta, seed=seed) if setting == "mixed" else ek.unseen_splits(meta)
    tr, te, fold = splits[fold_i]
    y = meta.withdrawn.values
    inner = {"module": meta.code_module.values[tr], "student": meta.id_student.values[tr]}
    reps = ek.representations(f, C, meta, tr, te, with_d=False)
    rows = []
    for rep in ("A", "B", "clicks_only", "reg_only"):
        Xtr, Xte, _ = reps[rep]
        for model in (["LR", "LGBM", "RF"] if rep in ("A", "B") else ["LR"]):
            if rep in ("clicks_only", "reg_only") and seed != 42:
                continue
            p_raw, p_cal, thr, info = ek.tune_fit_predict(model, Xtr, y[tr], inner, Xte, setting, rng_seed=seed)
            rows.append(_rows(meta, te, d, setting, fold, seed, rep, model, p_raw, p_cal))
    pd.concat(rows).to_parquet(out)
    return out.name


# ------------------------------------------------------------------------------ compression seeds
def compress_job(d, setting, fold_i, seed):
    out = EXT / f"compress_d{d}_{setting}_{fold_i}_s{seed}.parquet"
    if out.exists():
        return out.name
    meta, f, C = ek.load(d)
    splits = ek.mixed_splits(meta, seed=seed) if setting == "mixed" else ek.unseen_splits(meta)
    tr, te, fold = splits[fold_i]
    y = meta.withdrawn.values
    inner = {"module": meta.code_module.values[tr], "student": meta.id_student.values[tr]}
    reps = ek.representations(f, C, meta, tr, te)
    rows = []
    for rep in ("C", "D_pca_k50", "D_ppca_k50"):
        Xtr, Xte, _ = reps[rep]
        for model in ("LR", "LGBM"):
            p_raw, p_cal, thr, info = ek.tune_fit_predict(model, Xtr, y[tr], inner, Xte, setting, rng_seed=seed)
            rows.append(_rows(meta, te, d, setting, fold, seed, rep, model, p_raw, p_cal))
    pd.concat(rows).to_parquet(out)
    return out.name


# ------------------------------------------------------------------------------ LDA reference
def lda_job(d, setting, fold_i):
    """LDA on the click matrix C (one component for a binary target), fitted on training rows and labels only."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

    out = EXT / f"lda_d{d}_{setting}_{fold_i}.parquet"
    if out.exists():
        return out.name
    meta, f, C = ek.load(d)
    splits = ek.mixed_splits(meta) if setting == "mixed" else ek.unseen_splits(meta)
    tr, te, fold = splits[fold_i]
    y = meta.withdrawn.values
    inner = {"module": meta.code_module.values[tr], "student": meta.id_student.values[tr]}
    Ctr, Cte = np.nan_to_num(C[tr]), np.nan_to_num(C[te])  # LDA cannot use missing cells: absent activity types are zero
    rows = []
    for name, mk in (("D_lda", lambda: LDA(solver="svd", n_components=1)),
                     ("D_lda_shrink", lambda: LDA(solver="eigen", shrinkage="auto", n_components=1))):
        t = time.time()
        lda = mk().fit(Ctr, y[tr])
        ztr, zte = lda.transform(Ctr), lda.transform(Cte)
        fit_s = time.time() - t
        for model in ("LR", "LGBM"):
            p_raw, p_cal, thr, info = ek.tune_fit_predict(model, ztr, y[tr], inner, zte, setting)
            r = _rows(meta, te, d, setting, fold, 42, name, model, p_raw, p_cal)
            r["lda_fit_s"] = fit_s
            rows.append(r)
    pd.concat(rows).to_parquet(out)
    return out.name


# ------------------------------------------------------------------------------ regularisation
def regular_job(d, setting, fold_i):
    out = EXT / f"regular_d{d}_{setting}_{fold_i}.parquet"
    if out.exists():
        return out.name
    meta, f, C = ek.load(d)
    splits = ek.mixed_splits(meta) if setting == "mixed" else ek.unseen_splits(meta)
    tr, te, fold = splits[fold_i]
    y = meta.withdrawn.values
    spw = (y[tr] == 0).sum() / (y[tr] == 1).sum()
    reps = ek.representations(f, C, meta, tr, te, with_d=False)
    rows = []
    for rep in ("A", "B"):
        Xtr, Xte, _ = reps[rep]
        for name, mk in REG_CFG.items():
            if name.startswith("RF") and False:
                continue
            m = mk(spw, 42).fit(Xtr, y[tr])
            rows.append(_rows(meta, te, d, setting, fold, 42, rep, name, m.predict_proba(Xte)[:, 1]))
    pd.concat(rows).to_parquet(out)
    return out.name


# ------------------------------------------------------------------------------ temporal
def temporal_tasks(d):
    meta, _, _ = ek.load(d)
    meta["pidx"] = meta.code_presentation.map(PRES_ORDER)
    tasks = []
    for (mod, p), g in meta.groupby(["code_module", "code_presentation"]):
        pi = PRES_ORDER[p]
        tr_mask = (meta.code_module != mod) & (meta.pidx < pi)
        tr_mask &= ~meta.id_student.isin(set(g.id_student))
        if meta[tr_mask].code_module.nunique() >= 2 and meta[tr_mask].withdrawn.nunique() == 2:
            tasks.append((mod, p))
    return tasks


def temporal_job(d, mod, p):
    out = EXT / f"temporal_d{d}_{mod}_{p}.parquet"
    if out.exists():
        return out.name
    meta, f, C = ek.load(d)
    meta = meta.copy()
    meta["pidx"] = meta.code_presentation.map(PRES_ORDER)
    te = np.where((meta.code_module == mod) & (meta.code_presentation == p))[0]
    stu = set(meta.id_student.values[te])
    tr = np.where((meta.code_module != mod) & (meta.pidx < PRES_ORDER[p]) & ~meta.id_student.isin(stu))[0]
    loco_tr = np.where((meta.code_module != mod) & ~meta.id_student.isin(stu))[0]
    y = meta.withdrawn.values
    rows = []
    for name, trn in (("past_only", tr), ("loco_same_rows", loco_tr)):
        inner = {"module": meta.code_module.values[trn], "student": meta.id_student.values[trn]}
        reps = ek.representations(f, C, meta, trn, te, with_d=False)
        for rep in ("A", "B"):
            Xtr, Xte, _ = reps[rep]
            for model in ("LR", "LGBM"):
                p_raw, p_cal, _, _ = ek.tune_fit_predict(model, Xtr, y[trn], inner, Xte, "unseen")
                r = _rows(meta, te, d, name, f"{mod}_{p}", 42, rep, model, p_raw, p_cal)
                r["n_train"] = len(trn)
                rows.append(r)
    pd.concat(rows).to_parquet(out)
    return out.name


if __name__ == "__main__":
    mode = sys.argv[1]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 30
    if mode == "seeds":
        jobs = [(d, s, i, sd) for d in (0, 14, 28, 56) for sd in SEEDS for s, n in (("mixed", 5), ("unseen", 7)) for i in range(n)]
        jobs += [(d, s, i, sd) for d in (7, 42) for sd in [42] + SEEDS for s, n in (("mixed", 5), ("unseen", 7)) for i in range(n)]
        fn = seeds_job
    elif mode == "compress":
        jobs = [(d, s, i, sd) for d in (14, 28, 56) for sd in (1, 2, 3) for s, n in (("mixed", 5), ("unseen", 7)) for i in range(n)]
        fn = compress_job
    elif mode == "lda":
        jobs = [(d, s, i) for d in (0, 7, 14, 28, 42, 56) for s, n in (("mixed", 5), ("unseen", 7)) for i in range(n)]
        fn = lda_job
    elif mode == "regular":
        jobs = [(d, s, i) for d in (28, 56) for s, n in (("mixed", 5), ("unseen", 7)) for i in range(n)]
        fn = regular_job
    else:
        jobs = [(d, m, p) for d in (14, 28, 56) for m, p in temporal_tasks(d)]
        fn = temporal_job
    print(mode, len(jobs), "jobs", flush=True)

    def safe(*a):
        try:
            return fn(*a)
        except Exception:
            print("FAILED", a, traceback.format_exc()[-500:], flush=True)
            return "failed"

    t = time.time()
    for k, res in enumerate(Parallel(n_jobs=workers, return_as="generator_unordered")(delayed(safe)(*j) for j in jobs), 1):
        print(f"[{k}/{len(jobs)}] {res} (elapsed {time.time()-t:.0f}s)", flush=True)
