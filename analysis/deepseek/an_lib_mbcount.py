import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
mb = pd.read_parquet(f"{R}/ext/massbank/spectra.parquet", columns=["inchikey", "adduct"])
keep = mb.adduct.isin(("[M+H]+", "[M-H]-")) & mb.inchikey.notna()
print("massbank rows", len(mb), "kept", int(keep.sum()), "dropped", int((~keep).sum()))
print(mb.loc[keep, "adduct"].value_counts().to_dict())
