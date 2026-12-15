"""TASK_AN_DELTA step 1b: delta composition and formula reachability (corrected).

Fix vs 1.0: the bench truth's structure is train.parquet[inchikey14 == key] (the tier key),
not the sanpier key (analog_identity.py established that lookup); and the stored `delta` is
|qprec - lprec| with the sign already dropped by select_library_edges, so both +mod and -mod
must be tested.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
TOL = 0.005

NP = {"C5H8", "C5H8O2", "C5H8O4", "C6H10O4", "C6H10O5", "C2H2O", "CH2", "O"}
MODS = {
    "iso": {},
    "O": {"O": 1},
    "CH2": {"C": 1, "H": 2},
    "H2": {"H": 2},
    "H2O": {"H": 2, "O": 1},
    "C2H2O": {"C": 2, "H": 2, "O": 1},
    "C2H4O": {"C": 2, "H": 4, "O": 1},
    "C2H2": {"C": 2, "H": 2},
    "C6H10O5": {"C": 6, "H": 10, "O": 5},
    "C6H8O6": {"C": 6, "H": 8, "O": 6},
    "SO3": {"S": 1, "O": 3},
    "C5H8": {"C": 5, "H": 8},
    "C5H8O2": {"C": 5, "H": 8, "O": 2},
    "C5H8O4": {"C": 5, "H": 8, "O": 4},
    "C6H10O4": {"C": 6, "H": 10, "O": 4},
    "C2H2O2": {"C": 2, "H": 2, "O": 2},
    "CO2": {"C": 1, "O": 2},
    "CH2O": {"C": 1, "H": 2, "O": 1},
}
AW = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
      "S": 31.97207100, "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268,
      "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668}


def mod_mass(m):
    return sum(AW[e] * n for e, n in m.items())


def parse_formula(f):
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el:
            out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    pop = pd.read_parquet(WORK / "big_depth_population.parquet").set_index("key")
    nb = pd.read_parquet(WORK / "analog_var_neighbors_2ad.parquet")

    tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
    tsmi = {}
    for k, s in zip(tr.inchikey14.astype(str).values, tr.normalized_smiles.astype(str).values):
        tsmi.setdefault(k, s)
    print("train structures", len(tsmi))

    def formula(smi):
        m = Chem.MolFromSmiles(str(smi))
        return rdMolDescriptors.CalcMolFormula(m) if m is not None else None

    truths = {k: formula(tsmi.get(str(k), "")) for k in pop.index}

    # ---- A. which modifications the library's deltas actually hit
    masses = sorted((mod_mass(m), k) for k, m in MODS.items() if k != "iso")
    cnt, hit_total = {}, 0
    for d in nb.delta.astype(float).values:
        hits = [k for mu, k in masses if abs(mu - d) <= TOL]
        cnt[tuple(hits) or ("<none>",)] = cnt.get(tuple(hits) or ("<none>",), 0) + 1
        if hits:
            hit_total += 1
    print(f"\n== A. {len(nb)} anchors: {hit_total} hit a named modification ({100*hit_total/len(nb):.1f} %)")
    for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:12]:
        print(f"   {v:3d}  {k}")

    # ---- B. reachability with sign ambiguity
    rows = []
    for key, g in nb.groupby("key"):
        tf = truths.get(key)
        reach, reach_np, best = False, False, (0.0, None, [])
        for r in g.itertuples(index=False):
            af = formula(r.smiles) if r.smiles else None
            if af is None or tf is None:
                continue
            a = parse_formula(af)
            hits = [k for mu, k in masses if abs(mu - abs(float(r.delta))) <= TOL]
            ok, ok_np = False, False
            for k in hits:
                for sign in (1, -1):
                    f = dict(a)
                    for e, n in MODS[k].items():
                        f[e] = f.get(e, 0) + sign * n
                    f = {e: n for e, n in f.items() if n}
                    if f == parse_formula(tf):
                        ok = True
                        ok_np |= k in NP
            reach |= ok
            reach_np |= ok_np
            if float(r.modcos) >= best[0]:
                best = (float(r.modcos), float(r.delta), hits)
        rows.append(dict(key=key, truth_formula=tf, n_anchor=int(len(g)),
                         best_cos=best[0], best_delta=best[1], best_mods=best[2],
                         reachable=bool(reach), reachable_np=bool(reach_np)))

    df = pd.DataFrame(rows)
    print("\n== B. truth formula reachable as anchor_formula +/- delta-matched mod ==")
    print(f"   molecules            {len(df)}")
    print(f"   reachable (any mod)  {int(df.reachable.sum())} ({100*df.reachable.mean():.0f} %)")
    print(f"   reachable (NP mods)  {int(df.reachable_np.sum())}")
    print(f"   best anchor |delta|<=5 mDa: {int((df.best_delta.abs() <= TOL).sum())}")
    print(f"   best anchor delta histogram: {df.best_delta.round(2).value_counts().head(8).to_dict()}")
    print("   unreachable examples:")
    for r in df[~df.reachable].head(8).itertuples(index=False):
        print(f"     {r.key}  {r.truth_formula}  cos {r.best_cos:.3f} d {r.best_delta:8.3f} {r.best_mods}")

    out = dict(n_anchor=len(nb), n_molecules=len(df),
               delta_hits=dict((("|".join(k) if k else "<none>"), v) for k, v in cnt.items()),
               anchor_hit_frac=hit_total / max(len(nb), 1),
               reachable_any=int(df.reachable.sum()), reachable_np=int(df.reachable_np.sum()),
               rows=rows)
    (WORK / "an_delta_cov.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nsaved", WORK / "an_delta_cov.json")


if __name__ == "__main__":
    main()
