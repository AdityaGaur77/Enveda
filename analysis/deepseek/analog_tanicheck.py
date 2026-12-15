"""Cross-check the bench's truth analogue Tanimoto against the leakcheck."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
W = ROOT / "analysis/deepseek/work"
RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
PPM = 10.0


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return gen.GetFingerprintAsNumPy(m).astype(np.float32)


def tani(a, b):
    if a is None or b is None:
        return float("nan")
    i = float(a @ b)
    d = float(a.sum() + b.sum() - i)
    return i / d if d > 0 else 0.0


mass = np.load(PC / "pc_mass.npy", mmap_mode="r")
off = np.load(PC / "pc_off.npy", mmap_mode="r")
buf = np.load(PC / "pc_smiles.npy", mmap_mode="r")
ik = np.load(POP / "pc_ik14.npy", mmap_mode="r")

pop = pd.read_parquet(W / "big_depth_population.parquet")
d = json.loads((W / "analog_bench_smoke.json").read_text())
rows = {r["key"]: r for r in d["rows"]}
nb = pd.read_parquet(W / "analog_neighbors.parquet")

tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
tsmi = {}
for k, s in zip(tr.inchikey14.astype(str), tr.normalized_smiles.astype(str)):
    tsmi.setdefault(k, s)

for key in rows:
    r = pop[pop.key == key].iloc[0]
    m = float(r.mass)
    tol = m * PPM * 1e-6
    lo = int(np.searchsorted(mass, m - tol, "left"))
    hi = int(np.searchsorted(mass, m + tol, "right"))
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    smis = [raw[o[i] - o[0]:o[i + 1] - o[0]].decode("ascii", "ignore") for i in range(hi - lo)]
    keys = [ik[lo + i].decode("ascii", "ignore") for i in range(len(smis))]
    j = keys.index(key)
    g = nb[nb.key == key].sort_values("prank")
    t = fp(tsmi.get(key, ""))
    tp = fp(smis[j])
    tan_train = [tani(t, fp(s)) for s in g.smiles.head(5)]
    tan_pc = [tani(tp, fp(s)) for s in g.smiles.head(5)]
    print(key, "n_rows", len(smis), "truth_tmax(bench)", round(r["truth_tmax"], 3))
    print("  pubchem smiles", smis[j][:100])
    print("  train smiles  ", tsmi.get(key, "")[:100])
    print("  tani vs top-5 neighbors (train truth):", [round(x, 3) for x in tan_train])
    print("  tani vs top-5 neighbors (pubchem)    :", [round(x, 3) for x in tan_pc])
