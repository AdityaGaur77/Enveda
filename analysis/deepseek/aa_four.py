import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
K = pd.read_parquet(W / "big_depth_tims_spectra.parquet")
keys = ["IKLDONCUTITPII", "KTIRRMCGAIFFRV", "OHZSTKCPOINSIY", "XBPKJKMXFHIDCP"]
g = K[K.inchikey14.astype(str).isin(keys)]
print("rows", len(g))
print(g.groupby(["inchikey14", "adduct"]).size().to_string())
print(g[["inchikey14", "adduct", "precursor_mz", "instrument_type"]].head(20).to_string())
