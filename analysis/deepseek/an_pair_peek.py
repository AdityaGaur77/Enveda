import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
pop = pd.read_parquet(W / "big_depth_population.parquet")
print(pop.shape, list(pop.columns))
print(pop.head(3).to_string())
print("keys", pop.key.nunique(), "sanpier", pop.sanpier_key.nunique() if "sanpier_key" in pop else None)
sp = pd.read_parquet(W / "big_depth_tims_spectra.parquet")
print(sp.shape, list(sp.columns))
print(sp.head(2).to_string()[:800])
