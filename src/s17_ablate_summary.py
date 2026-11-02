"""Step 12b: summarise the drop-one / add-one analysis around B (unseen courses, macro AUC)."""
import sys

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CACHE, RESULTS  # noqa: E402

a = pd.concat([pd.read_parquet(p) for p in sorted((CACHE / "ext").glob("ablate_*.parquet"))])
m = a.groupby(["d", "model", "kind", "variant"]).auc.mean().reset_index()
base = m[m.kind == "base"].set_index(["d", "model"]).auc
m["delta_vs_B"] = m.apply(lambda r: r.auc - base[(r.d, r.model)], axis=1)
m.to_csv(RESULTS / "ext_ablate_summary.csv", index=False)
pd.set_option("display.width", 200)
for kind, label in (("full", "full sets"), ("drop", "drop one B feature (delta vs B)"), ("add", "add one A-only feature to B (delta vs B)")):
    t = m[m.kind == kind].pivot_table(index="variant", columns=["d", "model"], values="auc" if kind == "full" else "delta_vs_B")
    print(f"\n=== {label} ===")
    print(t.round(3).to_string())
print("\nbase B:", base.round(3).to_dict())
