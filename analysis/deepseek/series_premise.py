"""Cheap premise checks for TASK_SERIES, no tier scoring needed.

1. Do the 23 modified-cosine graph edges join molecules whose *truths* share a
   Murcko / generic scaffold?  Compare with random pairs on the same 100 molecules.
2. Inside each graph node's own +/-10 ppm window, how many distinct stored keys carry
   the truth scaffold?  (uses pc_mass/pc_off/pc_smiles directly, no model)
3. The oracle ceiling: if the neighbour's truth scaffold were known perfectly, how many
   candidates would be in that group?

Writes work/series_premise.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"


def scaffolds(smi):
    if not isinstance(smi, str) or not smi:
        return "", ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return "", ""
    try:
        m = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        m = ""
    try:
        base = MurckoScaffold.GetScaffoldForMol(mol)
        g = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(base))
    except Exception:
        g = ""
    return m, g


def main():
    alias = pd.read_csv(ROOT / "analysis/deepseek/big_depth_alias_keys.csv", dtype=str)
    smi = dict(zip(alias.key.astype(str), alias.smi.astype(str)))
    scaf = {k: scaffolds(v) for k, v in smi.items()}

    g = json.loads((WORK / "series_graph.json").read_text())
    edges = g["big_depth_edges"]

    # ---- 1. edge premise
    rows = []
    for a, b, w in edges:
        ma, ga = scaf.get(a, ("", ""))
        mb, gb = scaf.get(b, ("", ""))
        rows.append(dict(a=a, b=b, cos=w, same_m=bool(ma and ma == mb), same_g=bool(ga and ga == gb)))
    ed = pd.DataFrame(rows)
    keys = [k for k in scaf if scaf[k][0]]
    rng = np.random.default_rng(3)
    n_rand = 20000
    ix = [rng.choice(len(keys), 2, replace=False) for _ in range(n_rand)]
    r_m = np.mean([scaf[keys[i]][0] == scaf[keys[j]][0] for i, j in ix])
    r_g = np.mean([scaf[keys[i]][1] == scaf[keys[j]][1] for i, j in ix])
    out = dict(edges=len(ed), same_murcko=int(ed.same_m.sum()), same_generic=int(ed.same_g.sum()),
               random_murcko=float(r_m), random_generic=float(r_g))
    print("EDGE PREMISE", out, flush=True)
    print(ed.to_string(index=False), flush=True)
    ed.to_parquet(WORK / "series_premise_edges.parquet", index=False)
    (WORK / "series_premise.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    if "--skip-groups" in sys.argv:
        return

    # ---- 2. truth scaffold group inside each node's window
    mass = np.load(PC / "pc_mass.npy", mmap_mode="r")
    off = np.load(PC / "pc_off.npy", mmap_mode="r")
    buf = np.load(PC / "pc_smiles.npy", mmap_mode="r")
    ik = np.load(POP / "pc_ik14.npy", mmap_mode="r")
    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    m_of = dict(zip(pop.key.astype(str), pop.mass.astype(float)))

    rows = []
    for m in sorted({a for a, b, w in edges} | {b for a, b, w in edges}):
        if m not in m_of:
            continue
        target = m_of[m]
        tol = target * 10.0 * 1e-6
        lo = int(np.searchsorted(mass, target - tol, "left"))
        hi = int(np.searchsorted(mass, target + tol, "right"))
        if hi <= lo:
            rows.append(dict(mid=m, n_rows=0))
            continue
        o = np.asarray(off[lo:hi + 1], np.int64)
        raw = bytes(buf[o[0]:o[-1]])
        base = o[0]
        smis = [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]
        ukeys = {}
        for i, s in enumerate(smis):
            k = ik[lo + i].decode("ascii", "ignore")
            if k not in ukeys:
                ukeys[k] = s
        tm, tg = scaf.get(m, ("", ""))
        km, kg, bad = 0, 0, 0
        for k, s in ukeys.items():
            a, b = scaffolds(s)
            if not a:
                bad += 1
                continue
            km += a == tm
            kg += b == tg
        rows.append(dict(mid=m, n_rows=len(smis), n_keys=len(ukeys), bad=bad,
                         n_truth_murcko=km, n_truth_generic=kg,
                         frac_truth_murcko=km / max(1, len(ukeys) - bad),
                         frac_truth_generic=kg / max(1, len(ukeys) - bad),
                         degree=sum(1 for x, y, w in edges if m in (x, y))))
    gr = pd.DataFrame(rows)
    gr.to_parquet(WORK / "series_premise_groups.parquet", index=False)
    print("\nWINDOW GROUPS (33 graph nodes)", flush=True)
    print(gr.to_string(index=False), flush=True)
    out["groups"] = gr.to_dict("records")
    (WORK / "series_premise.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
