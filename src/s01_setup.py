"""Step 1: integrity checks + cache the 454MB click log as a compact daily table."""
import sys

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, DATA, KEY, load_enrollments, read_csv  # noqa: E402

enr = load_enrollments()
print("enrollments", len(enr), "students", enr.id_student.nunique(), "presentations", enr.pres.nunique())
assert len(enr) == 32593

vle = read_csv("vle", usecols=["id_site", "code_module", "code_presentation", "activity_type"])
print("vle sites", len(vle), "activity types", vle.activity_type.nunique())
assert not vle.duplicated(["id_site", "code_module", "code_presentation"]).any()

parts, n = [], 0
for chunk in pd.read_csv(DATA / "studentVle.csv", chunksize=2_000_000):
    n += len(chunk)
    chunk = chunk.merge(vle, on=["id_site", "code_module", "code_presentation"], how="left")
    assert chunk.activity_type.notna().all()
    parts.append(
        chunk.groupby(KEY + ["activity_type", "date"], observed=True, as_index=False).sum_click.sum()
    )
print("click rows", n)
assert n == 10_655_280
daily = pd.concat(parts).groupby(KEY + ["activity_type", "date"], as_index=False).sum_click.sum()
daily["activity_type"] = daily.activity_type.astype("category")
daily.to_parquet(CACHE / "daily_clicks.parquet")
print("cached daily table", daily.shape, "date range", daily.date.min(), daily.date.max())

asm = read_csv("assessments")
sa = read_csv("studentAssessment")
asm.to_parquet(CACHE / "assessments.parquet")
sa.merge(asm[["id_assessment", "code_module", "code_presentation"]], on="id_assessment").to_parquet(
    CACHE / "student_assessment.parquet"
)
enr.to_parquet(CACHE / "enrollments.parquet")
print("done")
