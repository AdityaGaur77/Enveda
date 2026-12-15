"""Per-molecule fire detail for the report."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
out = json.loads((ROOT / "analysis/deepseek/work/an_loss_bench.json").read_text(encoding="utf-8"))
df = pd.DataFrame(out["rows"])
dg = pd.DataFrame(out["diag"]).set_index("key")
cols = ["rank_base_warm", "rank_ship_warm", "rank_g1_warm", "rank_g2_warm",
        "rank_oracledet_warm", "rank_oracle10_warm",
        "rank_ship_cold", "rank_g1_cold", "rank_ship_colder", "rank_g1_colder"]
fired = df[df.key.isin(dg.index[dg.fired.apply(len) > 0])]
print(fired[cols].to_string())
print()
print(dg.loc[fired.key, ["fired", "mrl", "truth_smarts", "truth_demoted_fired",
                         "n_dem_ship_warm", "n_dem_cand_warm", "n_analog_warm"]].to_string())

# truth's own structure has which losses (from truth_smarts)
# convert per-molecule g1 delta on warm
g = fired[["key", "rank_ship_warm", "rank_g1_warm"]].copy()
g["d_rr25"] = g.apply(lambda r: (1/r.rank_g1_warm if r.rank_g1_warm and r.rank_g1_warm <= 25 else 0)
                      - (1/r.rank_ship_warm if r.rank_ship_warm and r.rank_ship_warm <= 25 else 0), axis=1)
print("\nper-molecule g1 mrr25 deltas (warm):")
print(g.to_string())
print("sum", g.d_rr25.sum(), "mean", g.d_rr25.mean())
