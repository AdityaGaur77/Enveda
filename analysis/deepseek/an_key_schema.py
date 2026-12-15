"""Schema/provenance probes for AN-KEY; writes no files."""
from pathlib import Path
import json
import pandas as pd
import rdkit

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
print("rdkit", rdkit.__version__)
for name in ("big_depth_population.parquet", "big_depth_tims_spectra.parquet",
             "analog_var_neighbors_2ad.parquet", "an_cold_enveda_neighbors.parquet"):
    d = pd.read_parquet(W / name)
    print("\n", name, d.shape)
    print(d.dtypes.to_string())
    print(d.head(2).to_string(index=False))
for k in range(3):
    d = pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet")
    e = pd.read_parquet(ROOT / f"work/out_v66-sim{k}/eng1_rows.parquet")
    print("\nshard", k, "rank_rows", d.shape, "mids", d.mid.nunique(),
          "eng1_rows", e.shape, "mids", e.mid.nunique())
    print("eng1 cols", e.columns.tolist()[:20])
    print("final-list lengths", d[d.final_rank <= 25].groupby("mid").size().value_counts().to_dict())
print("\ncommit csvs")
for p in sorted((ROOT / "kaggle").glob("*/**/submission.csv")):
    print(p.relative_to(ROOT), pd.read_csv(p).shape)
print("\nneighbour docs")
for p in (W / "analog_var_neighbors_2ad.parquet", W / "an_cold_enveda_neighbors.parquet"):
    print(p.name, "mids", pd.read_parquet(p, columns=["key"]).key.nunique())
