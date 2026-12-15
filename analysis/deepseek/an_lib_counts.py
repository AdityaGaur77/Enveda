import numpy as np
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
tr = pd.read_parquet(f"{R}/data/train.parquet", columns=["ingest_lib", "adduct", "inchikey14", "precursor_mz"])
print("train rows", len(tr), "keys", tr.inchikey14.nunique())
print("adducts", tr.adduct.value_counts().head(8).to_dict())
print("ingest_lib", tr.ingest_lib.value_counts().to_dict())
ok = tr.adduct.isin(["[M+H]+", "[M-H]-"])
print("train scorable rows", int(ok.sum()), "keys", tr.loc[ok, "inchikey14"].nunique())
print("enveda-180 scorable rows", int((ok & (tr.ingest_lib == "enveda-180")).sum()),
      "keys", tr.loc[ok & (tr.ingest_lib == "enveda-180"), "inchikey14"].nunique())

ex = pd.read_parquet(f"{R}/ext/extlibA/ext_meta.parquet")
print("\nextlibA rows", len(ex), "keys", ex.inchikey14.nunique())
print("adducts", ex.adduct.value_counts().head(10).to_dict())
print("source_library NIST rows", int(ex.source_library.astype(str).str.contains("NIST", case=False).sum()))
ok2 = ex.adduct.isin(["[M+H]+", "[M-H]-"]) & ~ex.source_library.astype(str).str.contains("NIST", case=False)
print("extlibA scorable rows", int(ok2.sum()), "keys", ex.loc[ok2, "inchikey14"].nunique())

mb = pd.read_parquet(f"{R}/ext/massbank/spectra.parquet")
print("\nmassbank rows", len(mb), "keys", mb.inchikey.nunique())
print("adducts", mb.adduct.value_counts().head(10).to_dict())
ok3 = mb.adduct.isin(["[M+H]+", "[M-H]-"])
print("massbank scorable rows", int(ok3.sum()), "keys", mb.loc[ok3, "inchikey"].nunique())
print("is_casmi_subset", mb.is_casmi_subset.value_counts().to_dict())
print("sources top", mb.source.value_counts().head(8).to_dict())
