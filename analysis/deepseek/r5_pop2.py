import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")
R = r"C:/Users/adity/Downloads/Enveda"

t = pq.read_table(R + "/data/train.parquet", columns=["inchikey14"])
train = set(pd.unique(t.column("inchikey14").to_pandas().astype(str)))
meta = pd.read_parquet(R + "/ext/extlib2/ext2_meta.parquet")
meta["inchikey14"] = meta.inchikey14.astype(str)
ins = meta.instrument.astype(str).str.lower()
pat = ins.str.contains("tof") | ins.str.contains("qft") | ins.str.contains("itft")
pos = meta.adduct.isin(["[M+H]+", "[M-H]-"])
ok = pat & pos & (~meta.inchikey14.isin(train)) & meta.normalized_smiles.notna() & (meta.inchikey14.str.len() == 14)
m = meta[ok].copy()
print("rows", len(m), "structures", m.inchikey14.nunique())
print(m.instrument.value_counts().to_dict())
print(m.adduct.value_counts().to_dict())

mb = pd.read_parquet(R + "/ext/massbank/spectra.parquet", columns=["smiles","inchikey","formula","exact_mass","precursor_mz","adduct","ion_mode","instrument_type","num_peaks"])
mb["inchikey14"] = mb.inchikey.astype(str).str[:14]
mi = mb.instrument_type.astype(str).str.lower()
pat2 = mi.str.contains("tof") | mi.str.contains("qft") | mi.str.contains("itft")
mbk = mb[pat2 & mb.adduct.isin(["[M+H]+","[M-H]-"]) & (~mb.inchikey14.isin(train)) & mb.smiles.notna()]
print("mb kept rows", len(mbk), "structures", mbk.inchikey14.nunique())
print("overlap with ext2 structures", len(set(mbk.inchikey14) & set(m.inchikey14)))
print("mb-only structures", len(set(mbk.inchikey14) - set(m.inchikey14)))
print(mbk.instrument_type.value_counts().head(10).to_dict())
