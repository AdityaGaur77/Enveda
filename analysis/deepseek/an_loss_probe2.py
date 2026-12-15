"""Probe 2: baseline notebook last cell + bench adducts + train timsTOF counts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")

nb = json.loads((ROOT / "analysis/deepseek/casmi26-p514-kz.analog.ipynb").read_text(encoding="utf-8"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
print("n cells", len(nb["cells"]), "n code", len(code))
last = code[-1]
src = "".join(last["source"])
print("last code cell len", len(src))
print(src[:3000])
print("...TAIL...")
print(src[-3000:])

pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")
sp = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_tims_spectra.parquet")
print("\nbench spectra", len(sp), "adducts", sp.adduct.astype(str).value_counts().to_dict())
print("modes", sp.ionization_mode.astype(str).value_counts().to_dict())
print("CE", sp.collision_energy_ev.describe().to_dict())
print("spectra per molecule", sp.groupby("inchikey14").size().describe().to_dict())
npeaks = sp.ms2_mzs.apply(len)
print("peaks per spectrum", npeaks.describe().to_dict())

# precursor charges
print("\nsample adduct strings", sp.adduct.astype(str).unique()[:10].tolist())

# train timsTOF availability for the floor fit
tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "instrument_type", "normalized_smiles"])
tr["inchikey14"] = tr.inchikey14.astype(str)
print("\ntrain rows", len(tr), "molecules", tr.inchikey14.nunique())
tim = tr[tr.instrument_type.astype(str).str.contains("tims", case=False)]
print("tims rows", len(tim), "tims molecules", tim.inchikey14.nunique())
print("tims smiles null", tim.normalized_smiles.isna().sum())
