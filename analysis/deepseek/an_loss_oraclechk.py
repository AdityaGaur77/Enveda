"""Diagnose the oracle arm: per-molecule rank_oracle vs rank_ship."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
out = json.loads((ROOT / "analysis/deepseek/work/an_loss_bench.json").read_text(encoding="utf-8"))
df = pd.DataFrame(out["rows"])
print(df[["key", "rank_ship_warm", "rank_oracle_warm", "rank_base_warm", "rank_g1_warm"]].head(15).to_string())
d = df[df.rank_oracle_warm.notna() | df.rank_ship_warm.notna()]
diff = d[(d.rank_oracle_warm.fillna(99) != d.rank_ship_warm.fillna(99))]
print("\nmolecules where oracle rank != ship rank:", len(diff))
print(diff[["key", "rank_ship_warm", "rank_oracle_warm", "rank_g1_warm"]].to_string())

diag = pd.DataFrame(out["diag"])
print("\ndiag of those:")
print(diag[diag.key.isin(diff.key)][["key", "fired", "n_dem_oracle_warm", "n_dem_ship_warm",
                                     "truth_demoted_fired", "truth_smarts"]].to_string())
