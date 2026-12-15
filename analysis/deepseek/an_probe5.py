from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "work"

t = pd.concat([pd.read_csv(WORK / f"out_v66-sim{k}" / "sim_truth.csv") for k in range(6)], ignore_index=True)
t["mid"] = t.mid.astype(str)
t["ik"] = t.ik.astype(str)
print("sim truth rows", len(t), "shards", t.shard.nunique(), "cls1", t.cls1.value_counts().to_dict())
print("ik len", t.ik.str.len().value_counts().to_dict())

keys = pa.array(sorted(set(t.ik)))
tbl = pq.read_table(ROOT / "data/train.parquet", columns=["inchikey14", "ingest_lib", "adduct"],
                    filters=[("inchikey14", "in", keys)])
print("train rows matching sim truth ik:", tbl.num_rows)
if tbl.num_rows:
    d = tbl.to_pandas()
    print("distinct ik:", d.inchikey14.nunique(), "of", len(keys))
    print("ingest_lib:", d.ingest_lib.value_counts().head(8).to_dict())
    print("adduct:", d.adduct.value_counts().head(8).to_dict())
    hit = set(d.inchikey14.astype(str))
    print("sim truths present in train.parquet:", len(hit & set(t.ik)), "of", t.ik.nunique())
