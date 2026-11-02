"""Shared paths and loaders for the OULAD unseen-course withdrawal project."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "open+university+learning+analytics+dataset"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
CACHE.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

KEY = ["code_module", "code_presentation", "id_student"]
MODULES = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
SEED = 42


def read_csv(name, **kw):
    return pd.read_csv(DATA / f"{name}.csv", na_values=["?"], **kw)


def load_enrollments():
    """One row per enrollment: background + registration + label columns."""
    info = read_csv("studentInfo")
    reg = read_csv("studentRegistration")
    df = info.merge(reg, on=KEY, validate="1:1")
    df["withdrawn"] = (df.final_result == "Withdrawn").astype(int)
    df["pres"] = df.code_module + "_" + df.code_presentation
    return df


def risk_set(df, d):
    """Fixed definition: registered on or before day d and not unregistered on or before day d.

    Enrollments with a missing registration date are kept (45 rows). Withdrawn students
    without an unregistration date (93) and non-Withdrawn students with one (9) are dropped
    because the withdrawal day is unknown / contradicts the label.
    """
    bad = ((df.withdrawn == 1) & df.date_unregistration.isna()) | (
        (df.withdrawn == 0) & df.date_unregistration.notna()
    )
    ok = (df.date_registration.fillna(-10_000) <= d) & ~(df.date_unregistration <= d)
    return df[ok & ~bad].copy()
