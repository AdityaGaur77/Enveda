import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
meta = pd.read_parquet(f"{R}/ext/extlibA/ext_meta.parquet", columns=["adduct", "source_library", "inchikey14"])
ist = meta.source_library.astype(str).str.contains("NIST", case=False)
print("extlibA rows", len(meta), "NIST rows", int(ist.sum()), "NIST keys", meta.loc[ist, "inchikey14"].nunique())
print(meta.loc[~ist, "source_library"].astype(str).str.split(";").explode().value_counts().head(8).to_string())
mb = pd.read_parquet(f"{R}/ext/massbank/spectra.parquet", columns=["source"])
print("massbank sources", mb.source.value_counts().to_dict())
st = pd.read_parquet(f"{R}/analysis/deepseek/work/anlib/ext_struct.parquet")
print("ext library structures", len(st))
