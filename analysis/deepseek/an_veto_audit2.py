"""Anchor-level leak audit: is the query ever one of its own analogs (libkey == key)?"""
import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")

for nb in ("analog_var_neighbors_2ad.parquet", "an_cold_enveda_neighbors.parquet", "an_slots_nb_warm.parquet"):
    d = pd.read_parquet(W / nb)
    cols = list(d.columns)
    if "libkey" not in cols:
        print(nb, cols, "-> no libkey column")
        continue
    d["key"] = d["key"].astype(str)
    d["libkey"] = d["libkey"].astype(str)
    rows = d.groupby("key")
    self_anchor = d[d["libkey"] == d["key"]]
    n_rows = len(rows)
    n_bad = self_anchor["key"].nunique()
    # top-1 anchor self?
    top1 = d.sort_values(["key", "prank"]).groupby("key").first()
    top1_self = int((top1["libkey"] == top1.index.astype(str)).sum())
    print(f"{nb}: rows {n_rows}  rows with a self-anchor {n_bad}  top-1 anchor is self {top1_self}")
    if n_bad:
        print("   self-anchor pranks:", self_anchor["prank"].value_counts().head().to_dict())
