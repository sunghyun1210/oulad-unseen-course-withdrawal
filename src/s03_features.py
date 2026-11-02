"""Step 3: build and cache features for each cutoff day."""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE  # noqa: E402
from features import A_COLS, B_COLS, build  # noqa: E402

CUTS = [int(x) for x in sys.argv[1:]] or [0, 14, 28, 56]
enr = pd.read_parquet(CACHE / "enrollments.parquet")
from features import _load_daily  # noqa: E402

daily = _load_daily()
asm = pd.read_parquet(CACHE / "assessments.parquet")
sa = pd.read_parquet(CACHE / "student_assessment.parquet")

for d in CUTS:
    t = time.time()
    meta, f, C, cn = build(d, enr, daily, asm, sa)
    meta.to_parquet(CACHE / f"meta_d{d}.parquet")
    f.to_parquet(CACHE / f"feat_d{d}.parquet")
    np.save(CACHE / f"C_d{d}.npy", C)
    pd.Series(cn).to_csv(CACHE / f"Cnames_d{d}.csv", index=False)
    print(f"d={d}: n={len(meta)} A={len(A_COLS)} B={len(B_COLS)} C={C.shape[1]} "
          f"C_nan_share={np.isnan(C).mean():.3f} time={time.time()-t:.0f}s", flush=True)
    # leakage sanity: nothing dated after d was used (matrix has columns only up to d by construction)
    assert cn[-1].endswith(f"|{d}")
    assert f[A_COLS].isna().sum().sum() <= f.date_registration.isna().sum()
