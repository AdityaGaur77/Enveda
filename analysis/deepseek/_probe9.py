import json
import os

import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"
pb = os.path.join(ROOT, r"ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark")

mc = pd.read_parquet(os.path.join(pb, "main_candidates.parquet"))
print("scenarios:", mc.scenario.value_counts().to_dict())
for sc in mc.scenario.unique():
    d = mc[mc.scenario == sc]
    print(f"\n== {sc}: mols {d.molecule.nunique()}, cands/mol median {d.groupby('molecule').size().median():.0f}, "
          f"truth in cands {float(d.groupby('molecule').is_truth.any().mean()):.3f}")
db = mc[mc.scenario == "dbdrop"] if "dbdrop" in set(mc.scenario) else None
if db is not None:
    print(db.head(5).to_string())

# spectra source: read the eval scripts
for f in ["np_eval.py", "main_eval.py", "np_poolfz.py"]:
    src = open(os.path.join(pb, f), encoding="utf-8").read()
    print(f"\n===== {f} (first 60 lines) =====")
    print("\n".join(src.splitlines()[:60]))
