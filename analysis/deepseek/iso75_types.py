"""AN_ISO75 stage D: consolidate descriptors, assign an explicit error type, and
replicate the type count on the clean bench_npc rank-1 errors.

Types (fixed before the audit, adjusted only where the descriptors are demonstrably
blind to the difference; every override is listed in the report):
  A_regio      same formula, same ring-size multiset, same ring count, unmatched
               atom composition equal -> the difference is where a group sits
  B_ring       ring-size multiset or ring count changes (fusion/size/topology)
  C_sugar      sugar (monosaccharide ring) count or ring size changes
  D_func       same skeleton, composition of the changed part differs (functional
               group swap / bond-order or lactone<->acid change)
  E_family     formula changes, or the two are different molecular families
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
R = Path(r"C:/Users/adity/Downloads/Enveda"); W = R / "analysis/deepseek/work"


def ring_sizes(m):
    return sorted(len(r) for r in m.GetRingInfo().AtomRings())


def sugar_rings(m):
    out = []
    for ring in m.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [m.GetAtomWithIdx(i) for i in ring]
        if sum(a.GetSymbol() == "O" for a in atoms) != 1:
            continue
        if any(a.GetIsAromatic() for a in atoms):
            continue
        if any(a.GetSymbol() == "C" and a.GetHybridization() != Chem.HybridizationType.SP3
               for a in atoms if a.GetSymbol() == "C"):
            continue
        exo = 0
        for i in ring:
            a = m.GetAtomWithIdx(i)
            if a.GetSymbol() != "C":
                continue
            for nb in a.GetNeighbors():
                if nb.GetSymbol() == "O" and nb.GetIdx() not in ring:
                    exo += 1
        if exo >= 2:
            out.append(len(ring))
    return sorted(out)


def mcs(a, b, timeout=30):
    res = rdFMCS.FindMCS([a, b], ringMatchesRingOnly=False, completeRingsOnly=False,
                         timeout=timeout, bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                         atomCompare=rdFMCS.AtomCompare.CompareElements)
    return res.numAtoms, Chem.MolFromSmarts(res.smartsString) if res.numAtoms else None


def unmatched_comp(m, q):
    if q is None:
        return None
    match = m.GetSubstructMatch(q)
    if not match:
        return None
    un = set(range(m.GetNumAtoms())) - set(match)
    seq = tuple(sorted(m.GetAtomWithIdx(i).GetSymbol() for i in un))
    # per-element counts only; order-invariant
    return tuple(sorted(seq))


def features(tsmi, ismi):
    mt, mi = Chem.MolFromSmiles(tsmi), Chem.MolFromSmiles(ismi)
    if mt is None or mi is None:
        return None
    ft = rdMolDescriptors.CalcMolFormula(mt); fi = rdMolDescriptors.CalcMolFormula(mi)
    rt, ri = ring_sizes(mt), ring_sizes(mi)
    st, si = sugar_rings(mt), sugar_rings(mi)
    n, q = mcs(mt, mi)
    ut, ui = unmatched_comp(mt, q), unmatched_comp(mi, q)
    nmin = min(mt.GetNumHeavyAtoms(), mi.GetNumHeavyAtoms())
    scaf_t = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mt))
    scaf_i = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mi))
    gen = lambda m: Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(
        MurckoScaffold.GetScaffoldForMol(m)))
    f = dict(same_formula=int(ft == fi), t_formula=ft, i_formula=fi,
             same_ring_sizes=int(rt == ri), nrings_t=len(rt), nrings_i=len(ri),
             ring_t=".".join(map(str, rt)), ring_i=".".join(map(str, ri)),
             n_sugar_t=len(st), n_sugar_i=len(si),
             sugar_t=".".join(map(str, st)), sugar_i=".".join(map(str, si)),
             mcs=n, mcs_frac=round(n / nmin, 3) if nmin else 0.0,
             un_comp_equal=int(ut == ui), un_t="".join(ut or ()), un_i="".join(ui or ()),
             same_scaffold=int(scaf_t == scaf_i), same_generic=int(gen(mt) == gen(mi)),
             n_heavy_t=mt.GetNumHeavyAtoms(), n_heavy_i=mi.GetNumHeavyAtoms())
    f["type"] = classify(f)
    return f


def classify(f):
    if not f["same_formula"] or f["mcs_frac"] < 0.30:
        return "E_family"
    if f["n_sugar_t"] != f["n_sugar_i"] or f["sugar_t"] != f["sugar_i"]:
        return "C_sugar"
    if not f["same_ring_sizes"]:
        return "B_ring"
    if f["un_comp_equal"] and f["mcs_frac"] >= 0.50:
        return "A_regio"
    if f["mcs_frac"] >= 0.50:
        return "D_func"
    return "E_family"


if __name__ == "__main__":
    d = pd.read_parquet(W / "iso75_pairs.parquet")
    rows = []
    for _, r in d.iterrows():
        f = features(r["t_smiles"], r["i_smiles"])
        rows.append(dict(mid=r["mid"], ship=r["ship"], tan=r["tan_morgan"],
                         pop_t=r["t_pop"], pop_i=r["i_pop"],
                         np_t=r["np_score_t"], np_i=r["np_score_i"], **f))
    x = pd.DataFrame(rows)
    x.to_csv(W / "iso75_types.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    print(x[["mid", "ship", "same_formula", "tan", "mcs", "mcs_frac", "same_ring_sizes",
             "ring_t", "ring_i", "n_sugar_t", "n_sugar_i", "un_comp_equal", "un_t", "un_i",
             "type"]].to_string())
    print("\nTYPE COUNTS (rule)")
    print(x.type.value_counts().to_string())
