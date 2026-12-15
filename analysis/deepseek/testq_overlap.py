import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda\data"
te = pd.read_parquet(ROOT + r"\test.parquet", columns=["molecule_id", "spectrum_id", "precursor_mz", "adduct"])
print("test", te.shape)
print(te.head())
cols = pd.read_parquet(ROOT + r"\train.parquet").columns.tolist() if False else None
import pyarrow.parquet as pq
sch = pq.read_schema(ROOT + r"\train.parquet")
print("train cols", sch.names)
tr = pd.read_parquet(ROOT + r"\train.parquet", columns=["spectrum_id", "molecule_id"])
print("train", tr.shape)
s1 = set(te.spectrum_id.astype(str))
s2 = set(tr.spectrum_id.astype(str))
print("test spectrum_ids in train:", len(s1 & s2), "/", len(s1))
print("test molecule_ids in train:", len(set(te.molecule_id.astype(str)) & set(tr.molecule_id.astype(str))),
      "/", te.molecule_id.nunique())
print("train molecule_id sample", tr.molecule_id.astype(str).head(3).tolist())
