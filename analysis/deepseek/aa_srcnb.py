import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

tr = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14"]).to_pandas()
src = tr.drop_duplicates("inchikey14").set_index("inchikey14").ingest_lib

nb = pd.read_parquet(W / "analog_neighbors.parquet")
nb["libsrc"] = nb.libkey.map(src)
nb["qsrc"] = nb.key.map(src)
print("neighbour pairs", len(nb), "keys", nb.key.nunique())
print("\nneighbour lib source (all 6000 pairs):")
print(nb.libsrc.value_counts(dropna=False).to_string())
print("\ntop-5 pairs source:")
top5 = nb[nb.prank <= 5]
print(top5.libsrc.value_counts(dropna=False).to_string())
print("\ntop-1 source:")
print(nb[nb.prank == 1].libsrc.value_counts(dropna=False).to_string())
print("\nsame source as query (enveda-180):")
print("all pairs", float((nb.libsrc == nb.qsrc).mean()), "top5", float((top5.libsrc == top5.qsrc).mean()),
      "top1", float((nb[nb.prank == 1].libsrc == nb[nb.prank == 1].qsrc).mean()))
print("\nper query: share of top-5 neighbours from enveda-180")
share = top5.assign(en=top5.libsrc.eq("enveda-180")).groupby("key").en.mean()
print(share.describe().to_string())
print("queries with all top-5 enveda-180:", int((share == 1).sum()), "/", len(share))
print("queries with 0 top-5 enveda-180:", int((share == 0).sum()))
# the nearest distinct analogue used in analog.md is top-1 by cosine
print("\ntop-1 cosine by lib source")
print(nb[nb.prank == 1].groupby("libsrc").modcos.describe().to_string())
