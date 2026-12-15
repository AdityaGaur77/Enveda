import pandas as pd, numpy as np, pyarrow.parquet as pq
from collections import Counter
p = "data/train.parquet"
t = pd.read_parquet(p, columns=["inchikey14", "ingest_lib", "normalized_smiles", "ionization_mode", "num_peaks"])
print("rows", len(t))
print("unique ik14", t.inchikey14.nunique(), "unique smiles", t.normalized_smiles.nunique())
print(t.ingest_lib.value_counts().to_string())
print(t.ionization_mode.value_counts().to_string())
print("num_peaks p50/p90", np.percentile(t.num_peaks, [50, 90]))
print("per ik14 rows", t.groupby("inchikey14").size().describe().to_string())
bench = pd.read_parquet("work/hardbench/bench_hard_mols.parquet", columns=["key"])
bk = set(bench.key)
print("bench ik14", len(bk), "overlap with train", t.inchikey14.isin(bk).sum(), "rows")
print("train rows outside bench", (~t.inchikey14.isin(bk)).sum())
