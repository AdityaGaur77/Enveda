"""Bench-side scan: truth substructure prevalence + raw loss hit counts (no floor)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
from an_loss_trainfit import LOSSES, LMASS, LTOL, PATT, adduct_shift

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

mol = pd.read_parquet(ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet",
                      columns=["key", "smiles"])
pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")
j = pop.merge(mol, left_on="sanpier_key", right_on="key", how="left", suffixes=("", "_m"))

patt = {k: Chem.MolFromSmarts(v) for k, v in PATT.items()}
loss_smarts = {n: sm for n, _, sm in LOSSES}
rows = []
for r in j.itertuples(index=False):
    m = Chem.MolFromSmiles(str(r.smiles))
    Chem.RemoveStereochemistry(m)
    has = {n: any(m.HasSubstructMatch(patt[k]) for k in sm) for n, sm in loss_smarts.items()}
    rows.append(dict(key=str(r.key), **{f"has_{n}": int(v) for n, v in has.items()}))
hasdf = pd.DataFrame(rows)
print("truth substructure prevalence (n=100):")
print(hasdf[[c for c in hasdf.columns if c.startswith("has_")]].sum().to_string())

# raw loss detection over all bench spectra
sp = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_tims_spectra.parquet")
sp["inchikey14"] = sp.inchikey14.astype(str)
mass = dict(zip(hasdf.key, pop.mass))
hits = np.zeros(len(LOSSES))
nspec = 0
mol_any = {n: 0 for n, _, _ in LOSSES}
per_mol = {}
for ik, g in sp.groupby("inchikey14"):
    mrl = np.zeros(len(LOSSES))
    for r in g.itertuples(index=False):
        sh = adduct_shift(r.adduct, float(mass[ik]))
        if sh is None:
            continue
        eff = float(r.precursor_mz) - sh
        mz = np.asarray(r.ms2_mzs, np.float64)
        it = np.asarray(r.ms2_normalized_intensities, np.float64)
        if it.max() <= 0 or not len(mz):
            continue
        nspec += 1
        losses = eff - mz
        match = np.abs(losses[:, None] - LMASS[None, :]) <= LTOL[None, :]
        h = match.any(0)
        rel = it / it.max()
        for jj in np.where(h)[0]:
            v = rel[match[:, jj]].max()
            if v > mrl[jj]:
                mrl[jj] = v
    for jj, (n, _, _) in enumerate(LOSSES):
        if mrl[jj] > 0:
            hits[jj] += 1
            mol_any[n] += 1
    per_mol[ik] = mrl
print("\nspectra scanned:", nspec)
print("molecules with any raw loss match / 100:")
for jj, (n, _, _) in enumerate(LOSSES):
    print(f"  {n:12s} {int(hits[jj]):3d}")
# mrl distribution per loss over molecules with a match
print("\nmrl (max rel int) quantiles per loss over matching molecules:")
for jj, (n, _, _) in enumerate(LOSSES):
    v = [float(m[jj]) for m in per_mol.values() if m[jj] > 0]
    if v:
        q = np.quantile(v, [0.5, 0.9, 1.0])
        print(f"  {n:12s} n={len(v):3d} p50 {q[0]:.3f} p90 {q[1]:.3f} max {q[2]:.3f}")

# how many of the raw-matched molecules' truths have the SMARTS (bench-side precision, no floor)
tm = hasdf.set_index("key")
agree = {n: [0, 0] for n, _, _ in LOSSES}
for ik, mrl in per_mol.items():
    if ik not in tm.index:
        continue
    for jj, (n, _, _) in enumerate(LOSSES):
        if mrl[jj] > 0:
            agree[n][1] += 1
            agree[n][0] += int(tm.loc[ik, f"has_{n}"])
print("\nbench-side raw agreement P(truth has SMARTS | loss matched):")
for n, (tp, nf) in agree.items():
    print(f"  {n:12s} {tp}/{nf}" + (f" = {tp/nf:.2f}" if nf else ""))
