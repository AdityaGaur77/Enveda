"""TASK_AN_DELTA step 1: what deltas does this library actually exhibit, and is the
truth's formula reachable as anchor_formula + delta?

Instrument: work/analog_var_neighbors_2ad.parquet (deployed choices, keep-8, truth's own key
excluded, CLEAN by group exclusion - analog.md).  One row per (molecule, anchor) with
delta = query precursor - anchor precursor (same adduct frame, so delta = neutral-mass difference).

Two questions, both answered without any new retrieval:
  A. cluster the 659 deltas at 5 mDa -> the modification table this library actually shows,
     instead of a textbook metabolite list.
  B. for each molecule: is truth_formula == anchor_formula + (a delta-matched modification)?
     That is the ceiling of any "formula = anchor + delta" boost: if it fails, the boost
     cannot fire on the truth at all and the idea is dead regardless of tuning.

Writes work/an_delta_cov.json and prints a compact report.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
TOL = 0.005  # 5 mDa

# modifications as element-count deltas (neutral); formula is built by addition
MODS = {
    "iso":   {},
    "O":     {"O": 1},
    "CH2":   {"C": 1, "H": 2},
    "H2":    {"H": 2},
    "H2O-":  {"H": -2, "O": -1},
    "C2H2O": {"C": 2, "H": 2, "O": 1},
    "C2H4O": {"C": 2, "H": 4, "O": 1},
    "C2H2":  {"C": 2, "H": 2},
    "C6H10O5": {"C": 6, "H": 10, "O": 5},
    "C6H8O6":  {"C": 6, "H": 8, "O": 6},
    "SO3":   {"S": 1, "O": 3},
    "C5H8":  {"C": 5, "H": 8},
    "C5H8O2": {"C": 5, "H": 8, "O": 2},
    "C5H8O4": {"C": 5, "H": 8, "O": 4},
    "C6H10O4": {"C": 6, "H": 10, "O": 4},
    "C2H2O2": {"C": 2, "H": 2, "O": 2},
    "CO2-":  {"C": -1, "O": -2},
    "CH2O":  {"C": 1, "H": 2, "O": 1},
}
AW = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
      "S": 31.97207100, "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268,
      "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668}


def mod_mass(m):
    return sum(AW[e] * n for e, n in m.items())


def parse_formula(f):
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if not el:
            continue
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    pop = pd.read_parquet(WORK / "big_depth_population.parquet").set_index("key")
    nb = pd.read_parquet(WORK / "analog_var_neighbors_2ad.parquet")

    # truth structures from train.parquet (filtered read)
    import pyarrow as pa
    import pyarrow.dataset as ds
    want = set(pop.sanpier_key.astype(str))
    dset = ds.dataset(str(ROOT / "data/train.parquet"), format="parquet")
    tab = dset.to_table(columns=["inchikey14", "normalized_smiles"],
                        filter=ds.field("inchikey14").isin(list(want)))
    truth = {}
    for ik, smi in zip(tab.column("inchikey14").to_pylist(), tab.column("normalized_smiles").to_pylist()):
        truth.setdefault(str(ik), str(smi))
    print("truth structures", len(truth), "/", len(want))

    def formula_of(smi):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        return rdMolDescriptors.CalcMolFormula(m)

    # ---- A. delta clustering on what the library shows
    deltas = np.sort(nb.delta.values.astype(float))
    clusters = []
    for d in deltas:
        if clusters and d - clusters[-1][-1] <= TOL:
            clusters[-1].append(d)
        else:
            clusters.append([d])
    cluster_rows = sorted(((float(np.mean(c)), len(c)) for c in clusters), key=lambda x: -x[1])
    print("\n== A. delta clusters at 5 mDa (top 20 by count) ==")
    for mu, n in cluster_rows[:20]:
        hit = [k for k, m in MODS.items() if abs(mod_mass(m) - mu) <= TOL]
        print(f"  {mu:10.4f} Da  n={n:3d}  {hit}")

    # ---- B. coverage: truth formula == anchor formula + delta-matched modification
    mods_by_mass = sorted(((mod_mass(m), k) for k, m in MODS.items()))
    rows, miss_examples = [], []
    for key, g in nb.groupby("key"):
        san = str(pop.loc[key, "sanpier_key"]) if key in pop.index else ""
        tf = formula_of(truth.get(san, "")) if san in truth else None
        best_cos, best_d, best_hit, any_hit = 0.0, None, [], False
        for r in g.itertuples(index=False):
            af = formula_of(r.smiles)
            if af is None:
                continue
            hit = [k for mu, k in mods_by_mass if abs(mod_mass(MODS[k]) - float(r.delta)) <= TOL]
            ok = False
            if tf is not None:
                a = parse_formula(af)
                for k in hit:
                    f = dict(a)
                    for e, n in MODS[k].items():
                        f[e] = f.get(e, 0) + n
                    f = {e: n for e, n in f.items() if n}
                    if f == parse_formula(tf):
                        ok = True
            if ok:
                any_hit = True
            if float(r.modcos) >= best_cos:
                best_cos, best_d, best_hit = float(r.modcos), float(r.delta), hit
        rows.append(dict(key=key, san=san, truth_formula=tf, n_anchor=int(len(g)),
                         best_cos=best_cos, best_delta=best_d, best_delta_mods=best_hit,
                         reachable=bool(any_hit)))
        if not any_hit and len(miss_examples) < 12 and tf:
            miss_examples.append((key, tf, best_cos, best_d, best_hit))

    df = pd.DataFrame(rows)
    reach = int(df.reachable.sum())
    print("\n== B. truth formula reachable as anchor_formula + delta-matched mod ==")
    print(f"  molecules with >=1 anchor : {len(df)}")
    print(f"  reachable                 : {reach} / {len(df)}  ({100*reach/max(len(df),1):.0f} %)")
    print(f"  best-cosine anchor delta 0: {int((df.best_delta.abs() <= TOL).sum())}")
    cold = df[~df.reachable]
    print("  misses (first 12): key            truth_formula  best_cos  best_delta  delta_mods")
    for r in miss_examples:
        print(f"    {r[0]}  {str(r[1]):16s} {r[2]:.3f} {r[3]:8.3f}  {r[4]}")

    out = dict(n_rows=len(nb), n_molecules=len(df), reachable=reach,
               clusters=[dict(mass=m, n=n, mods=[k for k in MODS if abs(mod_mass(MODS[k]) - m) <= TOL])
                         for m, n in cluster_rows],
               rows=rows)
    (WORK / "an_delta_cov.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nsaved", WORK / "an_delta_cov.json")


if __name__ == "__main__":
    main()
