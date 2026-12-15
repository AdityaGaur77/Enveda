"""Small report numbers from an_main_diag.parquet."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\anmain")
df = pd.read_parquet(OUT / "an_main_diag.parquet")
d = df.dropna(subset=["rank_A", "rank_N"]).copy()
print("n with both channels", len(d))


def mrr(r):
    r = np.asarray(r, float)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0).mean()


d["score_A"] = np.where(d.rank_A > 0, 1.0 / np.maximum(d.rank_A, 1), 0.0)
d["score_N"] = np.where(d.rank_N > 0, 1.0 / np.maximum(d.rank_N, 1), 0.0)
print(f"base order on this subset: {mrr(d.base_rank):.4f}")
print(f"analogue score alone:      {d.score_A.mean():.4f}  (top1 {np.mean(d.rank_A == 1):.3f})")
print(f"N-1c score alone:          {d.score_N.mean():.4f}  (top1 {np.mean(d.rank_N == 1):.3f})")
print(f"truth at ranks 2-5 on this subset: {int(((d.base_rank >= 2) & (d.base_rank <= 5)).sum())}")

# best possible: every truth at 2-5 moved to rank 1
b = np.array([1.0 / r for r in d.base_rank])
ideal = b.copy()
mask = (d.base_rank.values >= 2) & (d.base_rank.values <= 5)
ideal[mask] = 1.0
print(f"ceiling of the ranks-2-5 bucket on this subset: +{ideal.mean() - b.mean():.4f} MRR"
      f" (board {0.355 * (ideal.mean() - b.mean()):+.4f})")

# mass in ranks 2-5 on all 346
allb = np.array([1.0 / r for r in df.base_rank])
mass25 = allb.copy()
print(f"all 346: MRR {allb.mean():.4f}  ranks-2-5 mass "
      f"{np.mean(np.where((df.base_rank >= 2) & (df.base_rank <= 5), 1.0 / df.base_rank, 0.0)):.4f}")
