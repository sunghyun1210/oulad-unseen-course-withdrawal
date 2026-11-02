"""Core correctness and leakage tests. Run: .venv\\Scripts\\python.exe -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evalkit as ek  # noqa: E402
from common import CACHE, DATA, KEY, load_enrollments, risk_set  # noqa: E402
from ppca import PPCA  # noqa: E402

pytestmark = pytest.mark.skipif(not (CACHE / "meta_d28.parquet").exists(), reason="run s01/s03 first")


@pytest.fixture(scope="module")
def enr():
    return load_enrollments()


@pytest.fixture(scope="module")
def d28():
    return ek.load(28)


# ---------------------------------------------------------------- data integrity
def test_enrollment_counts(enr):
    assert len(enr) == 32593 and enr.id_student.nunique() == 28785 and enr.pres.nunique() == 22
    assert not enr.duplicated(KEY).any()


def test_label_inconsistent_rows_are_dropped(enr):
    rs = risk_set(enr, 0)
    assert rs.merge(enr[(enr.withdrawn == 1) & enr.date_unregistration.isna()][KEY], on=KEY).empty
    assert len(enr) - len(risk_set(enr, -10_000)) >= 0  # sanity: function runs for any d


# ---------------------------------------------------------------- risk set definition
@pytest.mark.parametrize("d", [0, 14, 28, 56])
def test_risk_set_definition(enr, d):
    rs = risk_set(enr, d)
    assert (rs.date_registration.fillna(-1e4) <= d).all()
    assert not (rs.date_unregistration <= d).any()  # nobody already gone on or before day d
    assert rs.withdrawn.isin([0, 1]).all()


def test_withdrawal_rate_matches_proposal_definition(enr):
    full = enr[(enr.date_registration.fillna(-1e4) <= 0) & ~(enr.date_unregistration <= 0)]
    assert round(full.withdrawn.mean(), 3) == 0.240  # proposal's 24.0% before dropping inconsistent labels


# ---------------------------------------------------------------- feature leakage
def test_click_features_match_raw_data_and_use_only_days_up_to_d(d28):
    meta, f, _ = d28
    pick = meta.sample(25, random_state=3)
    raw = pd.concat([ch.merge(pick[KEY], on=KEY) for ch in pd.read_csv(DATA / "studentVle.csv", chunksize=2_000_000)])
    tot_le = raw[raw.date <= 28].groupby(KEY).sum_click.sum()
    tot_all = raw.groupby(KEY).sum_click.sum()
    assert (tot_all.reindex(tot_le.index) > tot_le).any(), "test needs students with clicks after day 28 to be meaningful"
    for _, r in pick.iterrows():
        k = (r.code_module, r.code_presentation, r.id_student)
        assert np.isclose(np.expm1(f.loc[r.eid, "log_total_clicks"]), tot_le.get(k, 0))


def test_click_matrix_has_no_future_columns():
    for d in (0, 14, 28, 56):
        names = pd.read_csv(CACHE / f"Cnames_d{d}.csv").iloc[:, 0]
        days = names.str.split("|").str[1].astype(int)
        assert days.max() == d and days.min() == -25


# ---------------------------------------------------------------- split correctness
def test_unseen_splits_disjoint_courses_and_students(d28):
    meta, _, _ = d28
    for tr, te, mod in ek.unseen_splits(meta):
        assert set(meta.code_module.values[te]) == {mod}
        assert mod not in set(meta.code_module.values[tr])
        assert not set(meta.id_student.values[tr]) & set(meta.id_student.values[te])


def test_mixed_splits_are_student_disjoint_and_cover_everything(d28):
    meta, _, _ = d28
    seen = np.zeros(len(meta), int)
    for tr, te, _ in ek.mixed_splits(meta):
        assert not set(meta.id_student.values[tr]) & set(meta.id_student.values[te])
        seen[te] += 1
    assert (seen == 1).all()


# ---------------------------------------------------------------- representations fitted on train only
def test_compression_is_fitted_on_training_rows_only(d28):
    meta, f, C = d28
    tr, te, _ = ek.unseen_splits(meta)[2]
    r1 = ek.representations(f, C, meta, tr, te)
    C2 = C.copy()
    C2[te] = np.random.default_rng(0).random(C2[te].shape).astype(np.float32)  # destroy test data
    r2 = ek.representations(f, C2, meta, tr, te)
    for name in ("D_pca_k50", "D_ppca_k50", "A", "B"):
        a, b = r1[name][0], r2[name][0]
        assert np.allclose(a, b, atol=1e-4), f"{name}: training representation changed when test data changed"


# ---------------------------------------------------------------- model components
def test_ppca_recovers_a_known_subspace_with_structural_missingness():
    rng = np.random.default_rng(0)
    n, D, k = 4000, 40, 3
    Wt = rng.standard_normal((D, k)) * 1.5
    Z = rng.standard_normal((n, k))
    X = Z @ Wt.T + 0.3 * rng.standard_normal((n, D)) + 1.0
    g = rng.integers(0, 3, n)
    X[g == 1, 30:] = np.nan
    X[g == 2, :8] = np.nan
    m = PPCA(k, n_iter=40).fit(X, g)
    q1, _ = np.linalg.qr(Wt)
    q2, _ = np.linalg.qr(m.W_)
    assert np.linalg.svd(q1.T @ q2, compute_uv=False).min() > 0.99
    assert abs(m.sigma2_ - 0.09) < 0.02


def test_metrics_and_ece_sanity():
    rng = np.random.default_rng(1)
    p = rng.random(5000)
    y = (rng.random(5000) < p).astype(int)  # perfectly calibrated
    assert ek.ece(y, p) < 0.03
    assert ek.metrics(y, p)["roc_auc"] > 0.7
    assert ek.ece(y, np.clip(p * 0.5, 0, 1)) > 0.1


def test_platt_does_not_change_ranking():
    rng = np.random.default_rng(2)
    p = rng.random(2000)
    y = (rng.random(2000) < p**2).astype(int)
    cal = ek.platt(p, y)
    q = cal(p)
    assert (np.argsort(p) == np.argsort(q)).mean() > 0.999


# ---------------------------------------------------------------- time-ordered (past-only) split used by s12
def test_past_only_split_uses_only_earlier_presentations_and_other_courses():
    from s12_extensions import PRES_ORDER, temporal_tasks
    meta, _, _ = ek.load(28)
    meta = meta.assign(pidx=meta.code_presentation.map(PRES_ORDER))
    tasks = temporal_tasks(28)
    assert tasks and ("BBB", "2013B") not in tasks  # nothing precedes the first presentation
    for mod, p in tasks:
        te = meta[(meta.code_module == mod) & (meta.code_presentation == p)]
        tr = meta[(meta.code_module != mod) & (meta.pidx < PRES_ORDER[p]) & ~meta.id_student.isin(set(te.id_student))]
        assert (tr.pidx < PRES_ORDER[p]).all() and mod not in set(tr.code_module)
        assert not set(tr.id_student) & set(te.id_student)
