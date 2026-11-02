"""Step 2: EDA tables used in the report (risk-set sizes, per-course rates, early assessments)."""
import sys

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS, risk_set  # noqa: E402

enr = pd.read_parquet(CACHE / "enrollments.parquet")
asm = pd.read_parquet(CACHE / "assessments.parquet")
CUTS = [0, 7, 14, 28, 42, 56]

rows = []
for d in CUTS:
    rs = risk_set(enr, d)
    rows.append({"d": d, "n": len(rs), "withdraw_rate": rs.withdrawn.mean()})
    for m, g in rs.groupby("code_module"):
        rows.append({"d": d, "module": m, "n": len(g), "withdraw_rate": g.withdrawn.mean()})
rs_tab = pd.DataFrame(rows)
rs_tab.to_csv(RESULTS / "eda_riskset.csv", index=False)
print(rs_tab[rs_tab.module.isna()].drop(columns="module").to_string(index=False))
print(rs_tab.pivot(index="module", columns="d", values="withdraw_rate").round(3).to_string())
print(rs_tab.pivot(index="module", columns="d", values="n").to_string())

# assessments due by day d per module-presentation (non-exam)
a = asm[asm.assessment_type != "Exam"].copy()
for d in [14, 28, 56]:
    c = a[a.date <= d].groupby("code_module").size().reindex(sorted(enr.code_module.unique()), fill_value=0)
    print(f"non-exam assessments due by day {d}:", c.to_dict())
print("exam rows with missing date:", asm[(asm.assessment_type == "Exam") & asm.date.isna()].shape[0])
print("first non-exam due day per module:", a.groupby("code_module").date.min().to_dict())
print("pre-start unregistrations (<0):", int((enr.date_unregistration < 0).sum()))
bad = ((enr.withdrawn == 1) & enr.date_unregistration.isna()) | ((enr.withdrawn == 0) & enr.date_unregistration.notna())
print("dropped label-inconsistent rows:", int(bad.sum()))
