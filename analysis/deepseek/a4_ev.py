import pandas as pd, pyarrow.parquet as pq, numpy as np, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\Users\adity\Downloads\Enveda\data"
f = pq.ParquetFile(ROOT + r"\train.parquet")
stats = []
for rg in range(f.num_row_groups):
    t = f.read_row_group(rg, columns=["ingest_lib", "collision_energy_ev", "collision_energy_orig"]).to_pandas()
    ev = t.collision_energy_ev
    isnull = ev.isna()
    lst = ev[~isnull].head(3).tolist()
    multi = t.collision_energy_orig.astype(str).str.contains(",")
    stats.append(dict(rg=rg, n=len(t), lib=t.ingest_lib.value_counts().to_dict(),
                      ev_null=float(isnull.mean()), multi=float(multi.mean()),
                      ev_samples=[list(x) if hasattr(x, "__iter__") and not isinstance(x, str) else x for x in lst]))
for s in stats:
    print(s)
