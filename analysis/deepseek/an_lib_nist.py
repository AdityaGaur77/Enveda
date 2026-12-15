import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
mb = pd.read_parquet(f"{R}/ext/massbank/spectra.parquet",
                     columns=["source", "source_institution", "name", "license", "publication", "copyright", "authors", "is_casmi_subset"])
hit = mb.apply(lambda s: s.astype(str).str.contains("nist", case=False)).any(axis=1)
print("massbank rows", len(mb), "rows mentioning NIST anywhere", int(hit.sum()))
print(mb[hit].source.value_counts().to_dict())
print(mb[hit].is_casmi_subset.value_counts().to_dict())
print("is_casmi_subset rows", int(mb.is_casmi_subset.sum()))
sm = pd.read_parquet(f"{R}/ext/massbank/structures_with_fingerprints.parquet")
print("structures_with_fingerprints rows", len(sm), "unique keys", sm.inchikey.nunique())
