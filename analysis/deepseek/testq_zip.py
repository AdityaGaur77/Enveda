import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda\data")
ss = pd.read_csv(ROOT / "sample_submission.csv")
print("sample_submission", ss.shape, ss.columns.tolist())
print(ss.head(3).to_string()[:500])
te = pd.read_parquet(ROOT / "test.parquet", columns=["molecule_id"])
print("test molecules", te.molecule_id.nunique())
print("ids equal to sample_submission:", set(ss.molecule_id.astype(str)) == set(te.molecule_id.astype(str)))
print("overlap", len(set(ss.molecule_id.astype(str)) & set(te.molecule_id.astype(str))))

z = zipfile.ZipFile(ROOT / "enveda-CASMI26-molecule-id-mass-spectra.zip")
for i in z.infolist():
    print(f"{i.file_size:12d}  {i.filename}")
