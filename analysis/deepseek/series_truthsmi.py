import pandas as pd
from pathlib import Path

R = Path(r"C:\Users\adity\Downloads\Enveda")
c3 = pd.read_csv(R / "analysis/deepseek/big_depth_alias_keys.csv", dtype=str)
print(c3.shape, list(c3.columns))
print(c3.head(2).to_string()[:600])
pop = pd.read_parquet(R / "analysis/deepseek/work/big_depth_population.parquet")
hit = pop.key.astype(str).isin(c3.key.astype(str))
print("pop keys in c3", int(hit.sum()), "/", len(pop))
sub = c3[c3.key.astype(str).isin(pop.key.astype(str))]
print("cols with smiles?", [c for c in c3.columns if "smi" in c.lower() or "struct" in c.lower()])
# train normalized smiles
tr = pd.read_parquet(R / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
tr["inchikey14"] = tr.inchikey14.astype(str)
tr = tr.dropna(subset=["normalized_smiles"]).drop_duplicates("inchikey14")
m = sub.set_index("key").join(tr.set_index("inchikey14"), how="left")
print("truth smiles found", m.normalized_smiles.notna().sum(), "/", len(m))
