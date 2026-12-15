"""SCRATCH 1 (an_calib): inspect rank_rows / spectra / hedge dump schema."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")

rk = pd.read_parquet(ROOT / "work/out_v66-sim0/rank_rows.parquet")
print("rank_rows", rk.shape)
print("cols:", rk.columns.tolist())
print(rk.head(3).to_string())

sp = pd.read_parquet(ROOT / "work/msgpt/sim0_test.parquet")
print("\nsim0_test", sp.shape)
print("cols:", sp.columns.tolist())
print(sp.head(2).to_string())

d = json.load(open(ROOT / "analysis/deepseek/work/an_hedge_b_warm.json", encoding="utf-8"))
print("\nhedge dump rows", len(d["rows"]), "n", d["n"])
r = d["rows"][0]
for k, v in r.items():
    print(" ", k, str(v)[:100])

truths = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
print("\nsim_truth cols:", truths.columns.tolist(), truths.shape)
print(truths.head(3).to_string())
