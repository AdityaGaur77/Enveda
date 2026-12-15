"""How 'cold' is the cold library in chemical terms?

For each cold neighbour, does the anchor's own molecule (inchikey14) also have an enveda-180 row in
train.parquet?  Also: does the query's truth key itself appear outside enveda-180 (should be irrelevant,
it is excluded by key).
"""
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

tr = pq.read_table(ROOT / "data/train.parquet",
                   columns=["ingest_lib", "inchikey14"]).to_pandas()
tr["inchikey14"] = tr.inchikey14.astype(str)
en = set(tr.loc[tr.ingest_lib == "enveda-180", "inchikey14"].unique())

for name in ("analog_deployed_neighbors.parquet", "an_cold_enveda_neighbors.parquet",
             "an_cold2_neighbors.parquet"):
    nb = pd.read_parquet(W / name)
    nb["anchor_in_enveda"] = nb.libkey.astype(str).isin(en)
    per = nb.groupby("key").anchor_in_enveda.mean()
    print("=" * 70)
    print(name, "rows", len(nb), "queries", nb.key.nunique())
    print("  anchors whose molecule also has an enveda row:",
          round(float(nb.anchor_in_enveda.mean()), 3))
    print("  top-1 anchors with enveda row:", round(float(nb.loc[nb.prank == 1, "anchor_in_enveda"].mean()), 3))
    print("  queries with >=1 enveda-backed anchor:", int((per > 0).sum()), "/", len(per))
    print("  queries with all anchors enveda-backed:", int((per == 1).sum()))
