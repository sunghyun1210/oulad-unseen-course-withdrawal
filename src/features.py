"""Feature construction for a cutoff day d. Only records dated <= d are used."""
import numpy as np
import pandas as pd

from common import CACHE, KEY, read_csv, risk_set

REG_COLS = ["date_registration", "num_of_prev_attempts", "studied_credits"]
A_VLE = [
    "log_total_clicks", "log_clicks_last7", "log_clicks_first_week", "log_clicks_prestart",
    "active_days", "active_ratio", "log_max_daily", "log_mean_daily_active", "n_types_used",
    "recent_ratio",
]
A_SUB = ["n_sub", "n_late", "any_sub", "mean_days_early"]
A_COURSE = ["n_due", "n_missed", "no_assessment_due"]
A_COLS = REG_COLS + A_VLE + A_SUB + A_COURSE
B_COLS = [
    "num_of_prev_attempts", "studied_credits", "rel_reg_pct", "rel_total_clicks_pct",
    "rel_recent_clicks_pct", "rel_active_days_pct", "rel_types_pct", "rel_log_total_z",
    "rel_nsub_pct", "submitted_share", "late_share", "no_assessment_due",
]
LIM_COLS = REG_COLS + A_VLE + A_SUB  # module-agnostic set used for the replication check


def _load_daily():
    daily = pd.read_parquet(CACHE / "daily_clicks.parquet")
    daily["activity_type"] = daily.activity_type.astype(str)
    return daily


def activity_availability():
    """Which activity types exist in each module (from vle.csv); others are 'missing', not zero."""
    vle = read_csv("vle", usecols=["code_module", "activity_type"])
    types = sorted(vle.activity_type.unique())
    avail = vle.groupby("code_module").activity_type.agg(set)
    return types, avail


def build(d, enr, daily, asm, sa):
    rs = risk_set(enr, d).reset_index(drop=True)
    rs["eid"] = np.arange(len(rs))
    k = rs[KEY + ["eid"]]

    # ---- VLE aggregates (dates <= d) -------------------------------------------------
    sub = daily[daily.date <= d].merge(k, on=KEY, how="inner")
    tot = sub.groupby("eid").sum_click.sum()
    last7 = sub[sub.date > d - 7].groupby("eid").sum_click.sum()
    first7 = sub[(sub.date >= 0) & (sub.date <= min(6, d))].groupby("eid").sum_click.sum()
    pre = sub[sub.date < 0].groupby("eid").sum_click.sum()
    dayc = sub.groupby(["eid", "date"]).sum_click.sum().reset_index()
    act_days = dayc.groupby("eid").size()
    act_days_in = dayc[dayc.date >= 0].groupby("eid").size()
    max_daily = dayc.groupby("eid").sum_click.max()
    mean_daily = dayc.groupby("eid").sum_click.mean()
    ntypes = sub.groupby("eid").activity_type.nunique()

    f = pd.DataFrame(index=rs.eid)
    f["log_total_clicks"] = np.log1p(tot.reindex(f.index, fill_value=0))
    f["log_clicks_last7"] = np.log1p(last7.reindex(f.index, fill_value=0))
    f["log_clicks_first_week"] = np.log1p(first7.reindex(f.index, fill_value=0))
    f["log_clicks_prestart"] = np.log1p(pre.reindex(f.index, fill_value=0))
    f["active_days"] = act_days.reindex(f.index, fill_value=0)
    f["active_ratio"] = act_days_in.reindex(f.index, fill_value=0) / (max(d, 0) + 1)
    f["log_max_daily"] = np.log1p(max_daily.reindex(f.index, fill_value=0))
    f["log_mean_daily_active"] = np.log1p(mean_daily.reindex(f.index, fill_value=0))
    f["n_types_used"] = ntypes.reindex(f.index, fill_value=0)
    f["recent_ratio"] = np.expm1(f.log_clicks_last7) / (np.expm1(f.log_total_clicks) + 1)

    # ---- assessments (non-exam, not banked, dated <= d) -----------------------------
    a = asm[asm.assessment_type != "Exam"][["id_assessment", "code_module", "code_presentation", "date"]]
    a = a.rename(columns={"date": "due"})
    due_by_pres = a[a.due <= d].groupby(["code_module", "code_presentation"]).size().rename("n_due")
    s = sa[(sa.is_banked == 0) & (sa.date_submitted <= d)].merge(
        a, on=["id_assessment", "code_module", "code_presentation"], how="inner"
    )
    s["late"] = (s.date_submitted > s.due).astype(int)
    s["early"] = s.due - s.date_submitted
    s["due_ok"] = (s.due <= d).astype(int)
    g = s.groupby(KEY).agg(n_sub=("id_assessment", "size"), n_late=("late", "sum"),
                           mean_days_early=("early", "mean"), n_sub_due=("due_ok", "sum")).reset_index()
    rs = rs.merge(g, on=KEY, how="left").merge(due_by_pres.reset_index(), on=["code_module", "code_presentation"], how="left")
    for c in ["n_sub", "n_late", "n_sub_due", "n_due"]:
        rs[c] = rs[c].fillna(0)
    rs["mean_days_early"] = rs.mean_days_early.fillna(0)
    f["n_sub"] = rs.n_sub.values
    f["n_late"] = rs.n_late.values
    f["any_sub"] = (rs.n_sub > 0).astype(int).values
    f["mean_days_early"] = rs.mean_days_early.values
    f["n_due"] = rs.n_due.values
    f["n_missed"] = (rs.n_due - rs.n_sub_due).clip(lower=0).values
    f["no_assessment_due"] = (rs.n_due == 0).astype(int).values

    # ---- background ----------------------------------------------------------------
    for c in REG_COLS:
        f[c] = rs[c].values

    # ---- B: course-relative (cohort = module-presentation at day d) -----------------
    coh = rs.pres.values
    def pct(x):
        return pd.Series(x.values, index=f.index).groupby(coh).rank(pct=True).values
    f["rel_reg_pct"] = pct(-f.date_registration.fillna(f.date_registration.median()))  # earlier = higher
    f["rel_total_clicks_pct"] = pct(f.log_total_clicks)
    f["rel_recent_clicks_pct"] = pct(f.log_clicks_last7)
    f["rel_active_days_pct"] = pct(f.active_days)
    f["rel_types_pct"] = pct(f.n_types_used)
    grp = f.log_total_clicks.groupby(coh)
    f["rel_log_total_z"] = ((f.log_total_clicks - grp.transform("mean")) / (grp.transform("std") + 1e-6)).values
    f["rel_nsub_pct"] = np.where(f.no_assessment_due == 1, 0.0, pct(f.n_sub))
    f["submitted_share"] = np.where(rs.n_due > 0, rs.n_sub_due / rs.n_due.replace(0, 1), 0.0)
    f["late_share"] = np.where(rs.n_sub > 0, rs.n_late / rs.n_sub.replace(0, 1), 0.0)

    # ---- C: daily click matrix, activity types x days (-25..d) -----------------------
    types, avail = activity_availability()
    days = np.arange(-25, d + 1)
    tix = {t: i for i, t in enumerate(types)}
    C = np.zeros((len(rs), len(types) * len(days)), dtype=np.float32)
    ti = sub.activity_type.map(tix).values
    di = (sub.date.values - days[0]).astype(int)
    ei = sub.eid.values
    np.add.at(C, (ei, ti * len(days) + di), np.log1p(sub.sum_click.values).astype(np.float32))
    mask_missing = np.zeros_like(C, dtype=bool)
    for m, g_ in rs.groupby("code_module").groups.items():
        for t in types:
            if t not in avail[m]:
                j = tix[t] * len(days)
                C[np.ix_(rs.index.get_indexer(g_), np.arange(j, j + len(days)))] = np.nan
    cnames = [f"{t}|{x}" for t in types for x in days]

    meta = rs[KEY + ["pres", "withdrawn", "final_result"]].copy()
    meta["eid"] = np.arange(len(meta))
    meta["fail_or_wd"] = rs.final_result.isin(["Fail", "Withdrawn"]).astype(int).values
    return meta, f, C, cnames
