"""Compare my sanpier ranks (from the smoke parquet) against big_depth's published ranks for the same molecules."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
bd = pd.DataFrame(json.loads(
    (ROOT / "analysis/deepseek/work/big_depth_bench.json").read_text())["rows"])
mine = pd.read_parquet(ROOT / "analysis/deepseek/work/tierens_window_scores.parquet")

bd_r = {r["key"]: r["rank_model"] for r in bd.itertuples()}
print("big_depth molecules with rank_model:", len(bd_r))

for mid, g in mine.groupby("mid"):
    # my sanpier rank: max score per pck, rank among distinct pcks
    best = g.groupby("pck").sanpier.max().sort_values(ascending=False)
    rk = None
    for i, (k, v) in enumerate(best.items(), 1):
        if k == mid:
            rk = i
            break
    pub = bd_r.get(mid)
    print(f"  {mid}: my sanpier rank {rk}  big_depth rank_model {pub}  window rows {len(g)}")
