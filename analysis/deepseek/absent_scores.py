"""Which scorer ranks the SIM truth highest, per absent/2-5/6-25 bucket."""
import pathlib

import numpy as np
import pandas as pd

W = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Rr = pd.read_parquet(W / "budget/sim_rank_rows.parquet")
S = pd.read_parquet(W / "budget/sim_ranks.parquet")
T = pd.read_parquet(W / "budget/sim_truth.parquet")

# dedupe to one row per (mid, shard) candidate: the SIM bench has one row per candidate
R = Rr.copy()
for c in ("gl", "ice", "lib_max", "pop", "fused_score"):
    R[c] = pd.to_numeric(R[c], errors="coerce")

rows = []
for (mid, sh), g in R.groupby(["mid", "shard"], sort=False):
    y = g.is_truth.values == 1
    if not y.any():
        continue
    t = g[y].iloc[0]
    rec = dict(mid=mid, shard=int(sh), truth_fused=int(t.fused_rank))
    for c in ("gl", "ice", "lib_max", "pop", "fused_score"):
        v = g[c].values.astype(float)
        tv = float(t[c]) if pd.notna(t[c]) else np.nan
        if np.isnan(tv):
            rec[c] = np.nan
            continue
        rec[c] = 1 + int(np.sum(np.nan_to_num(v, nan=-np.inf) > tv))
    rows.append(rec)
D = pd.DataFrame(rows)
print("n molecules with a truth row:", len(D))
print("\nper-channel rank of the truth (median / top1 / top5 / top25):")
for c in ("gl", "ice", "lib_max", "pop", "fused_score"):
    v = D[c].dropna()
    if not len(v):
        continue
    print(f"  {c:12s} n {len(v):4d}  median {v.median():>6.0f}  top1 {float((v<=1).mean()):.3f}"
          f"  top5 {float((v<=5).mean()):.3f}  top25 {float((v<=25).mean()):.3f}")

buck = pd.cut(D.truth_fused, [0, 1, 5, 25, 10**9], labels=["rank1", "2-5", "6-25", ">25"])
print("\nby fused bucket, best-of-all-scores rank:")
sc = ["gl", "ice", "lib_max", "pop", "fused_score"]
D["best"] = D[sc].min(axis=1)
D["which"] = D[sc].idxmin(axis=1)
for lab, g in D.groupby(buck, observed=True):
    print(f"  {lab:>6s} n {len(g):4d}  best-of rank median {g.best.median():.0f}"
          f"  top1 {float((g.best<=1).mean()):.3f}  which {g.which.value_counts().to_dict()}")
