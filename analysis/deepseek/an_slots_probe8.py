import pandas as pd, pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
f = ROOT / "data/train.parquet"
pf = pq.ParquetFile(f)
print(pf.schema_arrow)
st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{i}/sim_truth.csv") for i in range(6)])
sim = set(st.ik.astype(str))
t = pq.read_table(f, columns=["inchikey", "adduct", "precursor_mz", "instrument_type"]).to_pandas()
print(t.shape, t.columns.tolist())
t["ik14"] = t.inchikey.astype(str).str.split("-").str[0]
print("sim keys in train", len(sim & set(t.ik14)), "of", len(sim))
s = t[t.ik14.isin(sim)]
print(s.adduct.value_counts().head(15))
print(s.instrument_type.value_counts().head(10))
print(s.groupby("ik14").size().describe())
