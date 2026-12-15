"""Compound-class rules from SMILES (RDKit), plus hardbench class diagnostics.

Classes are deliberately coarse and mutually exclusive, ordered by specificity:
peptide, carbohydrate, flavonoid, alkaloid, terpenoid, polyketide, lipid, phenylpropanoid, other.
"""

import re
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

CLASSES = ["peptide", "carbohydrate", "flavonoid", "alkaloid", "terpenoid",
           "polyketide", "lipid", "phenylpropanoid", "other"]

SM = {k: Chem.MolFromSmarts(v) for k, v in {
    "amide": "[NX3][CX3](=[OX1])[#6]",
    "lactone_ring": "[#6;R][CX3](=[OX1])[OX2;R]",
    "ester": "[#6][CX3](=[OX1])[OX2][#6]",
    "n_ring": "[NX3;R]",
    "n_methyl": "[NX3;H0]([CH3])",
    "flavone": "O=c1cc(-c2ccccc2)oc2ccccc12",
    "flavonol": "Oc1c(=O)c2ccccc2oc1-c1ccccc1",
    "isoflavone": "O=c1c(-c2ccccc2)coc2ccccc12",
    "flavanone": "O=C1CC(c2ccccc2)Oc2ccccc21",
    "chalcone": "[#6]C(=O)/C=C/c1ccccc1",
    "catechin": "Oc1cc2c(cc1O)OC(c1ccc(O)c(O)c1)C(O)C2",
    "methyl_branch": "[CH3][CX4]",
    "phenylprop": "c1ccccc1[CH2,CH]=[CH,CH2]",
    "sugar_oh": "[CX4;H1,H2]([OX2H1])[CX4;H1,H2]",
}.items()}

FLAV = ["flavone", "flavonol", "isoflavone", "flavanone", "chalcone", "catechin"]


def mol_class(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return "other"
    nN = sum(a.GetAtomicNum() == 7 for a in m.GetAtoms())
    nO = sum(a.GetAtomicNum() == 8 for a in m.GetAtoms())
    nC = sum(a.GetAtomicNum() == 6 for a in m.GetAtoms())
    rings = rdMolDescriptors.CalcNumRings(m)
    n_amide = len(m.GetSubstructMatches(SM["amide"]))

    if nN >= 2 and n_amide >= 2:
        return "peptide"
    # carbohydrate: aliphatic O-ring + >=3 hydroxyls, no N
    has_or = any(a.GetAtomicNum() == 8 and a.IsInRing() and not a.GetIsAromatic()
                 for a in m.GetAtoms())
    n_oh = sum(a.GetTotalNumHs() > 0 and a.GetAtomicNum() == 8 for a in m.GetAtoms())
    if has_or and n_oh >= 3 and nN == 0:
        return "carbohydrate"
    if nN == 0 and nO >= 2 and nC >= 12 and any(len(m.GetSubstructMatches(SM[k])) for k in FLAV):
        return "flavonoid"
    if nN >= 1 and (len(m.GetSubstructMatches(SM["n_ring"])) or
                     len(m.GetSubstructMatches(SM["n_methyl"]))):
        return "alkaloid"
    if nN == 0:
        nmeth = len(m.GetSubstructMatches(SM["methyl_branch"]))
        n_lact = len(m.GetSubstructMatches(SM["lactone_ring"]))
        n_est = len(m.GetSubstructMatches(SM["ester"]))
        if n_lact and nO >= 3 and nC >= 12:
            return "polyketide"
        if n_est >= 2 and nO >= 4:
            return "polyketide"
        if rings == 0 and nC >= 12 and nO <= 3:
            return "lipid"
        if nC >= 10 and (nmeth >= 2 or rings >= 4):
            return "terpenoid"
        if nC >= 8 and rings >= 1:
            return "phenylpropanoid"
    return "other"


def class_frame(smiles):
    return pd.Series([mol_class(s) for s in smiles], index=smiles.index)


if __name__ == "__main__":
    import collections
    bh = pd.read_parquet("work/hardbench/bench_hard.parquet",
                         columns=["mid", "smiles", "is_truth", "mass", "formula"])
    bh["cls"] = class_frame(bh["smiles"])
    print("rows", len(bh), "mols", bh.mid.nunique())
    print(bh.cls.value_counts(normalize=True).round(4).to_string())
    tr = bh[bh.is_truth == 1]
    print("\ntruth classes")
    print(tr.cls.value_counts(normalize=True).round(4).to_string())

    # class discriminativeness inside same-mass windows
    rows = []
    for mid, g in bh.groupby("mid"):
        t = g[g.is_truth == 1]
        if len(t) != 1:
            continue
        tcls = t.cls.iloc[0]
        cand = g[g.is_truth == 0]
        if len(cand) < 3:
            continue
        freq = cand.cls.value_counts(normalize=True)
        p_own = float(freq.get(tcls, 0.0))
        # add-one smoothed log-prior of the true class vs mean candidate
        vc = cand.cls.value_counts()
        n = len(cand)
        p = (vc.get(tcls, 0) + 1) / (n + len(CLASSES))
        rows.append(dict(mid=mid, n=len(g), tcls=tcls, p_own=p_own,
                         top_cls=freq.index[0], p_top=freq.iloc[0],
                         ncls=len(freq), logp_true=float(np.log(p)),
                         logp_mean=float(np.mean([np.log((vc.get(c, 0) + 1) / (n + len(CLASSES))) for c in CLASSES]))))
    d = pd.DataFrame(rows)
    print("\nwindow diagnosis n =", len(d))
    print("truth class share in own window: mean %.3f median %.3f, >0.5: %.3f" %
          (d.p_own.mean(), d.p_own.median(), (d.p_own > 0.5).mean()))
    print("mean #classes per window %.2f" % d.ncls.mean())
    print("window top class == truth class: %.3f" % (d.top_cls == d.tcls).mean())
    d.to_parquet("analysis/deepseek/work/cp_window_diag.parquet", index=False)
    bh[["mid", "smiles", "is_truth", "cls", "mass", "formula"]].to_parquet(
        "analysis/deepseek/work/cp_hardbench_cls.parquet", index=False)
