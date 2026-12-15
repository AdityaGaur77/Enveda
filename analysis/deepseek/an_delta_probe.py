import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

pop = pd.read_parquet(WORK / "big_depth_population.parquet")
nb = pd.read_parquet(WORK / "analog_var_neighbors_2ad.parquet")
tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
tsmi = {}
for k, s in zip(tr.inchikey14.astype(str).values, tr.normalized_smiles.astype(str).values):
    tsmi.setdefault(k, s)

mass = np.load(PC / "pc_mass.npy", mmap_mode="r")
off = np.load(PC / "pc_off.npy", mmap_mode="r")
buf = np.load(PC / "pc_smiles.npy", mmap_mode="r")

key = "AHSCPFJTOKRTJP"
row = pop[pop.key == key].iloc[0]
neutral = float(row.mass)
tol = neutral * 10e-6
lo = int(np.searchsorted(mass, neutral - tol, "left"))
hi = int(np.searchsorted(mass, neutral + tol, "right"))
o = np.asarray(off[lo:hi + 1], np.int64)
raw = bytes(buf[o[0]:o[-1]])
base = o[0]
smis = [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]
truth = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(tsmi[key]))
print("window rows", len(smis), "truth", truth, "truth smiles", tsmi[key][:90])

cnt = Counter()
bad = 0
for s in smis:
    m = Chem.MolFromSmiles(s)
    if m is None:
        bad += 1
        continue
    cnt[rdMolDescriptors.CalcMolFormula(m)] += 1
print("unparsed", bad, "distinct formulas", len(cnt))
print("top formulas", cnt.most_common(6))
print("count of truth formula", cnt.get(truth, 0))
print("\nsample rows:")
for s in smis[:6]:
    m = Chem.MolFromSmiles(s)
    print("   ", (rdMolDescriptors.CalcMolFormula(m) if m else "FAIL"), s[:110])
