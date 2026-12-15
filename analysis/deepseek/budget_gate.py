"""Per-molecule evidence gates on the SIM: does a low library score mark the molecules we get wrong?
Also sub-splits of the rank 2-5 / 6-25 buckets."""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = R / "analysis/deepseek/work/budget"
M = pd.read_parquet(OUT / "sim_buckets.parquet")
Rr = pd.read_parquet(OUT / "sim_rank_rows.parquet")
N = len(M)

# per-molecule leader lib_max (max over candidates) and truth lib_max
agg = Rr.groupby(["mid", "shard"]).agg(lib_max=("lib_max", "max")).reset_index()
M = M.merge(agg, on=["mid", "shard"], how="left")
print("molecule max lib_max describe:\n", M.lib_max.describe().round(3).to_string())

M["libbin"] = pd.cut(M.lib_max.astype(float), [-0.01, 0.5, 0.78, 0.9, 1.01],
                     labels=["<0.50", "0.50-0.78", "0.78-0.90", ">=0.90"])
g = M.groupby("libbin", observed=True).agg(n=("mid", "size"), top1=("rank", lambda r: (r == 1).mean()),
                                           mrr=("rr", "mean"), in25=("rank", lambda r: (r > 0).mean()),
                                           b=("bucket", lambda b: (b == "b_2_5").mean()))
g["share"] = g.n / N
print("\nby molecule max lib_max:")
print(g.round(3).to_string())

# gate simulation: fire when lib_max < thresh; on the fired set the pipeline rank1 accuracy vs the best
# alternative (promote a generated answer at rank 1).  Value of a rank-1 insert = (1 - current rr).
for t in (0.5, 0.78, 0.825, 0.9):
    f = M[M.lib_max < t]
    print(f"\ngate lib_max < {t}: fires {len(f)} ({len(f)/N:.1%}) | current rr {f.rr.sum()/N:.4f} "
          f"({f.rr.sum()/len(f):.3f}/mol) | absent share {(f['rank'] == 0).mean():.3f} | "
          f"at rank1 {(f['rank'] == 1).mean():.3f} | at 2-5 {((f['rank'] >= 2) & (f['rank'] <= 5)).mean():.3f}")

# sub-buckets of b and c
for b in ("b_2_5", "c_6_25"):
    d = M[M.bucket == b]
    print(f"\n{b}: n {len(d)}  oracle(global) {sum(1-1/r for r in d['rank'])/N:.4f}")
    print("  rank2 only:", int((d['rank'] == 2).sum()), "rank3:", int((d['rank'] == 3).sum()),
          "rank4-5:", int(d['rank'].isin([4, 5]).sum()))
    for lab, sub in (("lib>=0.78", d[d.lib_max >= 0.78]), ("lib<0.78", d[d.lib_max < 0.78])):
        print(f"  {lab}: n {len(sub)} ({len(sub)/len(d):.1%}), oracle(global) "
              f"{sum(1-1/r for r in sub['rank'])/N:.4f}, top1-ish mean rank {sub['rank'].mean():.2f}")
    print("  by src:", d.src.value_counts().to_dict(), "| by mode:", d["mode"].value_counts().to_dict())
    print("  by window bin:", d.winbin.value_counts().to_dict())

# hidden-equivalent arithmetic: what a rank-1 insert on the fired set is worth
print("\nHIDDEN arithmetic (400 mols, 0.481 probes; absent 0.40, b 0.075, c 0.03):")
for p in (0.04, 0.08, 0.15, 0.20, 0.30):
    print(f"  class-3 channel at rank 1 with precision {p:.2f} on the absent 40% -> +{0.40*p:.3f} MRR")
print("  promoting the 2-5 bucket fully -> +0.038 (oracle, 0.481 probe)")
print("  promoting the 6-25 bucket fully -> +0.02..0.03 (share 2-3% minus 0.004)")
