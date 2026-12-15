"""Numbers for analog.md: window size, neighbour-cosine gate, contribution by rank, timsTOF note."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 796 / 897
df = pd.DataFrame(json.loads((W / "analog_bench.json").read_text())["rows"]).set_index("key")
pop = pd.read_parquet(W / "big_depth_population.parquet")
sp = pd.read_parquet(W / "big_depth_tims_spectra.parquet")

print("molecules", len(df))
print("window rows  median %d  min %d  max %d" % (df.n_rows.median(), df.n_rows.min(), df.n_rows.max()))
print("unique keys  median %d  min %d  max %d" % (df.n_unique.median(), df.n_unique.min(), df.n_unique.max()))
print("query spectra adducts:", sp.adduct.value_counts().to_dict())

r = df.rank_amax_k5.astype(float)
print("\nanalog-only (top-5 neighbours, max weight) truth rank:")
for k in (1, 2, 5, 10, 25, 60):
    print(f"  <= {k:3d}: {int((r <= k).sum()):3d}  ({100 * (r <= k).mean():.0f}%)")
print("  median", r.median())

print("\n5-slot contribution (1/(2r), r<=5) by truth rank:")
for k in range(1, 6):
    n = int((r == k).sum())
    print(f"  rank {k}: n {n:2d}  mass {n / len(df) * (1 / (2 * k)):.4f}  gain {0.4 * Q * n / len(df) * (1 / (2 * k)):+.5f}")
print("  total gain %.5f" % (0.4 * Q * float(np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0).mean())))

print("\nneighbour cosine gate (top-1 library hit modified cosine):")
t1 = df.truth_top1_modcos.astype(float)
for g in (0.80, 0.85, 0.90, 0.95):
    m = t1 >= g
    print(f"  cos >= {g:.2f}: {int(m.sum()):3d} molecules, analog top5 {(r[m.values] <= 5).mean():.2f},"
          f" median rank {r[m.values].median():.0f}")

print("\nsearch ran on all 100; spectra per molecule:", sp.groupby("inchikey14").size().describe()[["min", "50%", "max"]].to_dict())
print("ionization:", sp.ionization_mode.value_counts().to_dict())
