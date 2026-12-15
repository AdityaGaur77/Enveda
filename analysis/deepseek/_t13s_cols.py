import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
sp = pd.read_parquet(W / "r5_spectra.parquet")
print(sp.columns.tolist())
print(sp.head(2).T)
