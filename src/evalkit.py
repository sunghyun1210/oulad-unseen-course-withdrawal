"""Splits, representations, tuned models, Platt calibration and metrics."""
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CACHE, SEED
from features import A_COLS, B_COLS, REG_COLS
from ppca import PPCA

warnings.filterwarnings("ignore")
FIXED_K = [10, 20, 50, 100]
VAR_T = [0.90, 0.95, 0.99]
KMAX_PCA = 450
RF_REPS = {"A", "B"}


def load(d):
    meta = pd.read_parquet(CACHE / f"meta_d{d}.parquet")
    f = pd.read_parquet(CACHE / f"feat_d{d}.parquet")
    C = np.load(CACHE / f"C_d{d}.npy")
    return meta, f, C


# ------------------------------------------------------------------------- splits
def mixed_splits(meta, n=5, seed=SEED):
    sgk = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return [(tr, te, f"fold{i}") for i, (tr, te) in enumerate(
        sgk.split(meta, meta.withdrawn, groups=meta.id_student))]


def unseen_splits(meta):
    out = []
    for m in sorted(meta.code_module.unique()):
        te = np.where(meta.code_module == m)[0]
        test_students = set(meta.id_student.values[te])
        tr = np.where((meta.code_module != m) & ~meta.id_student.isin(test_students))[0]
        out.append((tr, te, m))
    return out


# ------------------------------------------------------------------------- metrics
def ece(y, p, bins=10):
    order = np.argsort(p)
    e = 0.0
    for chunk in np.array_split(order, bins):
        e += len(chunk) / len(y) * abs(y[chunk].mean() - p[chunk].mean())
    return e


def metrics(y, p, thr=None):
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p), "ece": ece(y, p)}
    if thr is not None:
        pred = p >= thr
        tp = (pred & (y == 1)).sum()
        prec = tp / max(pred.sum(), 1)
        rec = tp / max((y == 1).sum(), 1)
        out.update(precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9))
    return out


def best_f1_threshold(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97)))
    f1 = [(2 * ((p >= t) & (y == 1)).sum() / max((p >= t).sum() + (y == 1).sum(), 1)) for t in ts]
    return ts[int(np.argmax(f1))]


def platt(p_oof, y_oof):
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=200).fit(lg(p_oof), y_oof)
    return lambda p: m.predict_proba(lg(p))[:, 1]


# ------------------------------------------------------------------------- representations
def _fill(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0, med)
    return np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)


def representations(f, C, meta, tr, te, with_d=True):
    """Return {name: (Xtr, Xte, fit_seconds)} for every representation, fit on train rows only."""
    reps = {}
    for name, cols in [("A", A_COLS), ("B", B_COLS), ("clicks_only", ["log_total_clicks"]), ("reg_only", REG_COLS)]:
        a, b = _fill(f[cols].values[tr].astype(float), f[cols].values[te].astype(float))
        reps[name] = (a, b, 0.0)
    Ctr, Cte = np.nan_to_num(C[tr]), np.nan_to_num(C[te])
    reps["C"] = (Ctr, Cte, 0.0)
    if not with_d:
        return reps
    t = time.time()
    pca = PCA(n_components=min(KMAX_PCA, Ctr.shape[1] - 1), svd_solver="randomized", random_state=SEED).fit(Ctr)
    ptr, pte = pca.transform(Ctr), pca.transform(Cte)
    tp = time.time() - t
    cs = np.cumsum(pca.explained_variance_ratio_)
    for k in FIXED_K:
        reps[f"D_pca_k{k}"] = (ptr[:, :k], pte[:, :k], tp)
    for q in VAR_T:
        k = min(int(np.searchsorted(cs, q) + 1), ptr.shape[1])
        reps[f"D_pca_v{int(q*100)}"] = (ptr[:, :k], pte[:, :k], tp)
    t = time.time()
    pp = PPCA(max(FIXED_K), n_iter=25, seed=SEED).fit(C[tr], meta.code_module.values[tr])
    ztr = pp.transform(C[tr], meta.code_module.values[tr])
    zte = pp.transform(C[te], meta.code_module.values[te])
    tpp = time.time() - t
    for k in FIXED_K:
        a = pp.transform(C[tr], meta.code_module.values[tr], k=k) if k != max(FIXED_K) else ztr
        b = pp.transform(C[te], meta.code_module.values[te], k=k) if k != max(FIXED_K) else zte
        reps[f"D_ppca_k{k}"] = (a, b, tpp)
    return reps


# ------------------------------------------------------------------------- models + tuning
def _make(model, params, spw, seed=SEED):
    if model == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], class_weight="balanced", max_iter=300))
    if model == "RF":
        return RandomForestClassifier(n_estimators=100, max_features="sqrt", class_weight="balanced_subsample",
                                      n_jobs=1, random_state=seed, **params)
    return LGBMClassifier(objective="binary", scale_pos_weight=spw, n_jobs=1, random_state=seed, verbose=-1,
                          force_row_wise=True, **params)


def _grid(model, rng, n_trials):
    if model == "LR":
        return [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)]
    if model == "RF":
        sp = dict(max_depth=[6, 12, None], min_samples_leaf=[5, 20, 50])
    else:
        sp = dict(num_leaves=[15, 31], learning_rate=[0.05, 0.1], n_estimators=[100, 200],
                  min_child_samples=[20, 50, 100], colsample_bytree=[0.5, 0.8], subsample=[0.8],
                  subsample_freq=[1])
    return [{k: v[rng.integers(len(v))] for k, v in sp.items()} for _ in range(n_trials)]


def tune_fit_predict(model, Xtr, ytr, gtr_inner, Xte, setting, rng_seed=SEED, n_trials=None):
    """Tune on the training rows only, return calibrated and raw test probabilities."""
    rng = np.random.default_rng(rng_seed)
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    n_trials = n_trials or {"LR": 4, "RF": 3, "LGBM": 4}[model]
    if setting == "unseen":  # inner folds are whole courses
        splits = list(GroupKFold(n_splits=min(3, len(set(gtr_inner["module"])))).split(Xtr, ytr, groups=gtr_inner["module"]))
    else:
        splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=rng_seed)
                      .split(Xtr, ytr, groups=gtr_inner["student"]))
    best = (-1, None, None)
    for params in _grid(model, rng, n_trials):
        oof = np.zeros(len(ytr))
        aps = []
        for a, b in splits:
            m = _make(model, params, spw, rng_seed).fit(Xtr[a], ytr[a])
            oof[b] = m.predict_proba(Xtr[b])[:, 1]
            aps.append(average_precision_score(ytr[b], oof[b]))
        if np.mean(aps) > best[0]:
            best = (np.mean(aps), params, oof)
    _, params, oof = best
    t = time.time()
    final = _make(model, params, spw, rng_seed).fit(Xtr, ytr)
    fit_s = time.time() - t
    t = time.time()
    p_raw = final.predict_proba(Xte)[:, 1]
    pred_s = time.time() - t
    cal = platt(oof, ytr)
    p_cal = cal(p_raw)
    thr = best_f1_threshold(ytr, cal(oof))
    return p_raw, p_cal, thr, dict(params=str(params), fit_s=fit_s, pred_s=pred_s, inner_ap=best[0])
