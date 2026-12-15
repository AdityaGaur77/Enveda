"""Debug the truth-absent problem: check window/keys for the first 2 population rows."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"

spec = importlib.util.spec_from_file_location("tr", ROOT / "analysis/deepseek/tierens_run.py")
tr = importlib.util.module_from_spec(spec)
sys.modules["tr"] = tr
spec.loader.exec_module(tr)

pop = pd.read_parquet(WORK / "big_depth_population.parquet")
sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
print("pop cols:", pop.columns.tolist())
print(pop.head(3).to_string())
print("\nspectra inchikey14 sample:", sp.inchikey14.astype(str).unique()[:5])

tr._init()
for i in range(2):
    key, mass = str(pop.key.iloc[i]), float(pop.mass.iloc[i])
    lo, hi, smis = tr._window(mass)
    keys = np.array([tr.W["ik"][lo + j] for j in range(len(smis))])
    print(f"\nrow {i}: key={key} mass={mass} window rows={len(smis)} lo={lo} hi={hi}")
    print("  key in window:", key in keys)
    pref = key[:8]
    hits = [k.decode('ascii', 'ignore') for k in keys if k.decode('ascii', 'ignore').startswith(pref)]
    print(f"  keys starting {pref}: {hits[:5]}")
    # also check sanpier_key
    sk = str(pop.sanpier_key.iloc[i])
    hits2 = [k.decode('ascii', 'ignore') for k in keys if k.decode('ascii', 'ignore') == sk]
    print(f"  sanpier_key {sk} in window: {bool(hits2)}")
    # spectra key
    rows = sp[sp.inchikey14 == key]
    print(f"  spectra rows for key: {len(rows)}, adducts: {rows.adduct.unique()}")
