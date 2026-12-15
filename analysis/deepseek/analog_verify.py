"""Hand verification of the analog ranking: why is the truth top-5?

For a few molecules, print the analog-scored top candidates with their structure, the Tanimoto
of each to the truth, and how much of the window is degenerate (unparseable / zero analog score).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(r"C:\Users\adity\Downloads\Enveda\ext\sanpier__casmi-spectrum-model-v1")))

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
W = ROOT / "analysis/deepseek/work"
PPM = 10.0
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return GEN.GetFingerprintAsNumPy(m).astype(np.float32)


def window(m):
    mass, off, buf = (np.load(PC / "pc_mass.npy", mmap_mode="r"),
                      np.load(PC / "pc_off.npy", mmap_mode="r"),
                      np.load(PC / "pc_smiles.npy", mmap_mode="r"))
    tol = m * PPM * 1e-6
    lo = int(np.searchsorted(mass, m - tol, "left"))
    hi = int(np.searchsorted(mass, m + tol, "right"))
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    return lo, [raw[o[i] - o[0]:o[i + 1] - o[0]].decode("ascii", "ignore") for i in range(hi - lo)]


pop = pd.read_parquet(W / "big_depth_population.parquet")
res = pd.DataFrame(json.loads((W / "analog_bench.json").read_text())["rows"]).set_index("key")
nb = pd.read_parquet(W / "analog_neighbors.parquet")
tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
tm = {}
for k, s in zip(tr.inchikey14.astype(str), tr.normalized_smiles.astype(str)):
    tm.setdefault(k, s)

good = res[(res.rank_amax <= 2) & (res.rank_model > 100)].index.tolist()[:2]
bad = res[(res.rank_amax > 60)].index.tolist()[:1]
keys = good + bad
for key in keys:
    r = pop[pop.key == key].iloc[0]
    g = nb[nb.key == key].sort_values("prank")
    lo, smis = window(float(r.mass))
    keys_w = [np.load(POP / "pc_ik14.npy", mmap_mode="r")[lo + i].decode("ascii", "ignore") for i in range(len(smis))]
    E = np.zeros((len(smis), 2048), np.float32)
    ok = np.zeros(len(smis), bool)
    for i, s in enumerate(smis):
        f = fp(s)
        if f is not None:
            E[i] = f
            ok[i] = True
    A = np.stack([fp(s) for s in g.smiles.astype(str) if fp(s) is not None])
    sw = np.array([float(x) for x in g.modcos.values])[:len(A)]
    inter = E @ A.T
    den = E.sum(1, keepdims=True) + A.sum(1)[None, :] - inter
    T = np.where(den > 0, inter / den, 0.0)
    amax = (T * sw[None, :]).max(1)
    t = fp(tm[key])
    tt = (E @ t) / (E.sum(1) + t.sum() - E @ t + 1e-9)
    ti = keys_w.index(key)
    print("=" * 90)
    print(key, "n_rows", len(smis), "parse_ok", int(ok.sum()), "amax==0", int((amax <= 0).sum()))
    print("  truth train smiles :", tm[key])
    print("  truth pubchem smis :", smis[ti])
    print("  truth amax", round(float(amax[ti]), 4), " Tani-to-self", round(float(tt[ti]), 3),
          " rank_amax", int(res.loc[key, "rank_amax"]), " rank_model", int(res.loc[key, "rank_model"]))
    order = np.argsort(-amax)
    seen = set()
    shown = 0
    for i in order:
        if keys_w[i] in seen:
            continue
        seen.add(keys_w[i])
        print(f"   {shown+1:2d} {keys_w[i]} amax {amax[i]:.4f} Tani_truth {tt[i]:.3f} pop {0} {smis[i][:70]}")
        shown += 1
        if shown >= 8:
            break
    print("  top-1 analog:", g.smiles.iloc[0], "modcos", round(float(g.modcos.iloc[0]), 3),
          "Tani_truth", round(float((((t * fp(g.smiles.iloc[0])).sum())
                                     / (t.sum() + fp(g.smiles.iloc[0]).sum() - (t * fp(g.smiles.iloc[0])).sum()))), 3))
