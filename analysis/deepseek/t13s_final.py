"""T13_SUBF step 6: pool formula homogeneity, arm ceilings, full B grid, final numbers."""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import n1_leakfree as N  # noqa: E402

c41 = N.load_c41()
formula, key = c41["_c2_chem"]()
pool = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "smiles"])
print("pool rows", len(pool))
smp = pool.groupby("qk").head(120)
smp = smp.sample(12, random_state=0)
for qk, g in smp.groupby("qk"):
    f = [formula(str(s)) for s in g.smiles]
    print(qk, "n", len(f), "unique formulas", len(set(f)), "top", Counter(f).most_common(2))

B = pickle.load(open(W / "t13s_bench.pkl", "rb"))
Q = B["Q"]
band = [d for d in Q if 2 <= d["t"] <= 5]


def rr(t):
    return 1.0 / t if 1 <= t <= 25 else 0.0


ceilB = sum(rr(2) - rr(d["t"]) for d in band)
ceilA = sum(rr(1) - rr(d["t"]) for d in Q if d["t"] == 2)
print("\nceiling ranks2-5 reorder", round(ceilB, 3), "units =", round(ceilB * 0.002, 4), "board-equiv")
print("ceiling rank-1 tie-break", round(ceilA, 3), "units =", round(ceilA * 0.002, 4), "board-equiv")
print("truth at 2 / 3 / 4 / 5:", [sum(1 for d in Q if d["t"] == k) for k in (2, 3, 4, 5)])

rep = json.load(open(W / "t13s_price.json"))
for tag in ("pre", "postwcap"):
    print("\nB grid", tag)
    for row in rep[tag]["B"]["grid"]:
        print("  d=%5s units %+0.3f fit %+0.3f test %+0.3f up %d down %d fires %d" %
              (row["par"][0], row["units"], row["fit"], row["test"], row["up"], row["down"], row["fires"]))
    print("A grid", tag)
    for row in rep[tag]["A"]["grid"]:
        print("  tau=%4s d=%5s units %+0.3f fires %d up %d down %d" %
              (row["par"][0], row["par"][1], row["units"], row["fires"], row["up"], row["down"]))
