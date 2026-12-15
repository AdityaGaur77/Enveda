"""Read-only one-query smoke test for AN-NP's analogue ranking."""
import json
from pathlib import Path

import pandas as pd

import an_np as n

pop = n._truth_table()
nb = pd.read_parquet(n.WORK / "analog_var_neighbors_2ad.parquet")
ref = json.loads((n.WORK / "analog_deployed_w4.json").read_text(encoding="utf-8"))
ref = {str(r["key"]): r for r in ref["rows"]}
row = next(r for r in pop.itertuples(index=False) if str(r.key) in set(nb.key.astype(str)))
key = str(row.key)
ana = [(str(r.smiles), float(r.modcos)) for r in nb[nb.key.astype(str) == key].itertuples(index=False)]
n._init_scorer(False)
got = n.calibration_job((key, float(row.mass), ana))
print("key", key, "observed", got["rank_np0"], "frozen", ref[key]["rank_amax"])
assert got["rank_np0"] == ref[key]["rank_amax"], (got["rank_np0"], ref[key]["rank_amax"])
print("SMOKE_OK")
