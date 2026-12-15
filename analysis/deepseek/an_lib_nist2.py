import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
cols = ["spectrum_id", "source", "source_institution", "name", "license", "publication", "copyright", "authors",
        "is_casmi_subset", "adduct", "inchikey"]
mb = pd.read_parquet(f"{R}/ext/massbank/spectra.parquet", columns=cols)
hit = mb.apply(lambda s: s.astype(str).str.contains("nist", case=False)).any(axis=1)
H = mb[hit]
print("rows", len(H))
for c in cols:
    v = H[c].astype(str)
    m = v.str.contains("nist", case=False)
    if m.any():
        print(f"--- field {c}: {int(m.sum())} rows")
        for x in v[m].head(4):
            print("   ", x[:160])
print("\nexample rows")
print(H.head(3).to_string())
H.to_parquet(f"{R}/analysis/deepseek/work/anlib/massbank_nist_rows.parquet", index=False)
