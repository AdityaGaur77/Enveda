import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
te = pd.read_parquet(ROOT / "data/test.parquet")
print("test", te.shape, "molecules", te.molecule_id.nunique())
print("adducts", te.adduct.value_counts().head(12).to_dict())
print("instrument", te.instrument_type.value_counts().to_dict())
sub = te[te.adduct.isin(["[M+H]+", "[M-H]-"])]
print("rows with H adducts", len(sub), "molecules", sub.molecule_id.nunique())
g = sub.groupby(["molecule_id", "adduct"]).size()
print("groups", len(g), "molecules in groups", g.index.get_level_values(0).nunique())
print("rows per group", g.value_counts().sort_index().to_dict())
pop = np.load(ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_mass.npy", mmap_mode="r")
print("pc tier rows", pop.shape, "mass range", float(pop[0]), float(pop[-1]))
# window size at 10 ppm for a few masses
for m in (100.0, 300.0, 600.0, 900.0, 1200.0):
    tol = m * 10 * 1e-6
    lo = int(np.searchsorted(pop, m - tol, "left"))
    hi = int(np.searchsorted(pop, m + tol, "right"))
    print(f"  m={m:7.1f} pm 10ppm window rows {hi - lo}")
