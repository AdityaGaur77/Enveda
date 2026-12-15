"""TASK_AN_DELTA step 2: how many tier structures share the truth's formula?

Any "formula = anchor + delta" boost can at best restrict the tier to the candidates that carry
one predicted formula.  So the resolution of the idea is set by the size of a formula class in
the +/-10 ppm window: if a formula occurs 60 times, a perfect formula prediction still leaves
rank ~60.  Count, per bench molecule, the distinct tier InChIKey-14s whose structure has the
truth's own formula - the most favourable case any delta hypothesis can ever achieve.

Writes work/an_delta_formula_sets.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
PPM = 10.0


def window(neutral, mass, off, buf):
    tol = float(neutral) * PPM * 1e-6
    lo = int(np.searchsorted(mass, float(neutral) - tol, "left"))
    hi = int(np.searchsorted(mass, float(neutral) + tol, "right"))
    if hi <= lo:
        return []
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    base = o[0]
    return [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]


def job(task):
    key, neutral, truth_formula = task
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    mass, off, buf, ik = _G[0], _G[1], _G[2], _G[3]
    smis = window(neutral, mass, off, buf)
    n_rows = len(smis)
    lo = int(np.searchsorted(mass, float(neutral) - float(neutral) * PPM * 1e-6, "left"))
    keys = [ik[lo + i].decode("ascii", "ignore") for i in range(n_rows)]
    seen, n_same, n_parsed = set(), 0, 0
    for smi, k in zip(smis, keys):
        if k in seen:
            continue
        seen.add(k)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        n_parsed += 1
        if rdMolDescriptors.CalcMolFormula(m) == truth_formula:
            n_same += 1
    return dict(key=key, truth_formula=truth_formula, n_rows=n_rows, n_keys=len(seen),
                n_parsed=n_parsed, n_same_formula=n_same)


_G = {}


def init():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _G[0] = np.load(PC / "pc_mass.npy", mmap_mode="r")
    _G[1] = np.load(PC / "pc_off.npy", mmap_mode="r")
    _G[2] = np.load(PC / "pc_smiles.npy", mmap_mode="r")
    _G[3] = np.load(POP / "pc_ik14.npy", mmap_mode="r")


def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    nb = pd.read_parquet(WORK / "analog_var_neighbors_2ad.parquet")
    have = set(nb.key.astype(str))

    tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
    tsmi = {}
    for k, s in zip(tr.inchikey14.astype(str).values, tr.normalized_smiles.astype(str).values):
        tsmi.setdefault(k, s)
    del tr

    tasks = []
    for r in pop.itertuples(index=False):
        k = str(r.key)
        if k not in have or k not in tsmi:
            continue
        m = Chem.MolFromSmiles(tsmi[k])
        if m is None:
            continue
        tasks.append((k, float(r.mass), rdMolDescriptors.CalcMolFormula(m)))
    print("tasks", len(tasks), flush=True)

    from multiprocessing import Pool
    with Pool(6, initializer=init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    df.to_parquet(WORK / "an_delta_formula_sets.parquet", index=False)
    s = df.n_same_formula
    print("\n== distinct tier keys in the +/-10 ppm window that carry the truth's formula ==")
    print(df[["n_rows", "n_keys", "n_same_formula"]].describe().to_string())
    print("\nquantiles of n_same_formula:",
          {q: int(s.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)})
    print("fraction of molecules with <=5 same-formula candidates: %.2f" % float((s <= 5).mean()))
    print("fraction with <=25                                    : %.2f" % float((s <= 25).mean()))
    out = dict(n=len(df), quantiles={str(q): int(s.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
               le5=float((s <= 5).mean()), le25=float((s <= 25).mean()),
               median_rows=int(df.n_rows.median()), median_keys=int(df.n_keys.median()))
    (WORK / "an_delta_formula_sets.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", WORK / "an_delta_formula_sets.json")


if __name__ == "__main__":
    main()
