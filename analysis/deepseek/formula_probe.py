import pandas as pd

W = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work"
sp = pd.read_parquet(f"{W}/big_depth_tims_spectra.parquet")
print("adducts:", sp.adduct.value_counts().to_dict())
print("modes:", sp.ionization_mode.value_counts().to_dict())
print("mols:", sp.inchikey14.nunique())
print("peaks p50/p90:", sp.ms2_mzs.apply(len).quantile([0.5, 0.9]).to_dict())
pop = pd.read_parquet(f"{W}/big_depth_population.parquet")
tr = pd.read_parquet(
    r"C:\Users\adity\Downloads\Enveda\data\train.parquet",
    columns=["inchikey14", "molecular_formula"],
    filters=[("inchikey14", "in", pop.key.tolist())],
)
tr["inchikey14"] = tr.inchikey14.astype(str)
f = tr.groupby("inchikey14").molecular_formula.agg(lambda v: v.dropna().iloc[0] if v.notna().any() else None)
print("truth formulas found:", f.notna().sum(), "/", len(pop))
print(f.head(10).to_dict())
