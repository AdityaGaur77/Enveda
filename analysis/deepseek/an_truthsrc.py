import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

pop = pd.read_parquet(W / "big_depth_population.parquet")
tr = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14", "instrument_type"]).to_pandas()
tr["inchikey14"] = tr.inchikey14.astype(str)
print("bench truths", len(pop), "keys unique", pop.key.nunique())
# all libs each key appears in
kl = tr.drop_duplicates(["inchikey14", "ingest_lib"])
one = kl.groupby("inchikey14").ingest_lib.agg(lambda s: "|".join(sorted(set(s))))
m = pop.assign(key=pop.key.astype(str)).key.map(one)
print("\ntruth key ingest_lib:")
print(m.value_counts(dropna=False).to_string())

# instrument of truth rows
ki = tr.drop_duplicates(["inchikey14", "instrument_type"]).groupby("inchikey14").instrument_type.agg(lambda s: "|".join(sorted(set(s.astype(str)))))
m2 = pop.assign(key=pop.key.astype(str)).key.map(ki)
print("\ntruth key instruments:")
print(m2.value_counts(dropna=False).to_string())
