"""AN_ISO75 stage A: build the 75 (truth, shipped-impostor) pairs and structural descriptors.

Judge = work/out_v69-fair{0,1,2}. Set = bucket C (truth shipped at rank 2..25) with
r2_v != 1 (no engine-1 rescue at shipped rank 2) == the 75 molecules in an_gold.md.

Writes analysis/deepseek/work/iso75_pairs.parquet  (+ iso75_pairs.csv for eyeballing).
No rules, no fitting: descriptors only.
"""
import json, os, re, sys, itertools
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"

# ---------------- load judge ------------------------------------------------
rk = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)

buck = pd.read_parquet(W / "ag_buckets2_rows.parquet")
sel = buck[(buck.bucket == "C_in_25_not_rank1") & (buck.r2_v != 1)].copy()
mids = set(sel.mid.astype(str))
print("selected mids", len(mids))

pairs = []
for mid in sorted(mids):
    g = rk[rk.mid == mid]
    sub = g[g.sub_rank <= 25].sort_values("sub_rank")
    tr = sub[sub.is_truth == 1]
    if not len(tr) or not len(sub):
        print("MISSING", mid); continue
    tr = tr.iloc[0]; im = sub.iloc[0]
    pairs.append(dict(
        mid=mid, ship=int(tr.sub_rank),
        t_smiles=str(tr.smiles), i_smiles=str(im.smiles),
        t_key=str(tr.key), i_key=str(im.key),
        t_formula=str(tr.formula), i_formula=str(im.formula),
        t_pop=None, i_pop=None,
        t_v=int(tr.v_rank), i_v=int(im.v_rank),
        t_e=int(tr.e_rank), i_e=int(im.e_rank),
        t_pc=int(tr.pc_rank), i_pc=int(im.pc_rank),
        t_gl=float(tr.gl) if pd.notna(tr.gl) else np.nan,
        i_gl=float(im.gl) if pd.notna(im.gl) else np.nan,
        t_ice=float(tr.ice) if pd.notna(tr.ice) else np.nan,
        i_ice=float(im.ice) if pd.notna(im.ice) else np.nan,
        t_fused=float(tr.fused_score), i_fused=float(im.fused_score),
        lib_max=float(im.lib_max) if pd.notna(im.lib_max) else np.nan,
    ))
df = pd.DataFrame(pairs)
print("pairs", len(df), "same formula", int((df.t_formula == df.i_formula).sum()))

# ---------------- popularity / NP flags -------------------------------------
pop = pd.read_csv(R / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_popularity.csv",
                  usecols=["inchikey14", "pop", "log1p_substances", "log1p_pubmed", "log1p_patents",
                           "np_coconut", "np_lotus", "np_npatlas", "pubchem_cid"])
pop = pop.drop_duplicates("inchikey14").set_index("inchikey14")
for side in ("t", "i"):
    k = df[f"{side}_key"]
    df[f"{side}_pop"] = k.map(pop["pop"]).astype(float).values
    df[f"{side}_cid"] = k.map(pop["pubchem_cid"]).values
    for c in ("np_coconut", "np_lotus", "np_npatlas"):
        df[f"{side}_{c}"] = k.map(pop[c]).values

# ---------------- RDKit descriptors ----------------------------------------
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFMCS, rdMolDescriptors, DataStructs
RDLogger.DisableLog("rdApp.*")

# NP-likeness (Ertl, RDKit Contrib)
sys.path.append(os.path.join(Chem.RDConfig.RDContribDir, "NP_Score"))
import npscorer
NPM = npscorer.readNPModel()

SAP = {  # sugar-ish ring SMARTS
    "pyranose": Chem.MolFromSmarts("[#6;R]1[#6;R][#6;R][#6;R][#6;R][#8;R]1"),
    "furanose": Chem.MolFromSmarts("[#6;R]1[#6;R][#6;R][#6;R][#8;R]1"),
    "anomeric": Chem.MolFromSmarts("[#6;R]([#8;R])[#8;!R]"),
}
FUNC = {
    "OH": Chem.MolFromSmarts("[#8;H1]"),
    "OMe": Chem.MolFromSmarts("[#8;H0]-[#6;H3]"),
    "C=O": Chem.MolFromSmarts("[#6]=[#8]"),
    "COOH": Chem.MolFromSmarts("[#6](=[#8])-[#8;H1]"),
    "COOR": Chem.MolFromSmarts("[#6](=[#8])-[#8;H0]"),
    "CON": Chem.MolFromSmarts("[#6](=[#8])-[#7]"),
    "NH2": Chem.MolFromSmarts("[#7;H2]"),
    "NH": Chem.MolFromSmarts("[#7;H1]"),
    "N": Chem.MolFromSmarts("[#7;H0]"),
    "glycosidicO": Chem.MolFromSmarts("[#8;H0](-[#6;R])-[#6;!R]"),
    "epoxide": Chem.MolFromSmarts("[#6;R]1[#8;R][#6;R]1"),
    "aromatic": Chem.MolFromSmarts("a"),
}


def rinfo(m):
    ri = m.GetRingInfo()
    sizes = sorted(len(r) for r in ri.AtomRings())
    return len(sizes), sizes


def desc(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    d = dict(ok=True, n_heavy=m.GetNumHeavyAtoms(), n_ring_atoms=sum(1 for a in m.GetAtoms() if a.IsInRing()),
             n_arom=sum(1 for a in m.GetAtoms() if a.GetIsAromatic()),
             rot=rdMolDescriptors.CalcNumRotatableBonds(m),
             hbd=rdMolDescriptors.CalcNumHBD(m), hba=rdMolDescriptors.CalcNumHBA(m),
             tpsa=rdMolDescriptors.CalcTPSA(m), clogp=rdMolDescriptors.CalcCrippenDescriptors(m)[0],
             fsp3=rdMolDescriptors.CalcFractionCSP3(m))
    nr, sizes = rinfo(m)
    d["n_rings"] = nr
    d["ring_sizes"] = ".".join(map(str, sizes))
    for k, patt in SAP.items():
        d["n_" + k] = len(m.GetSubstructMatches(patt))
    for k, patt in FUNC.items():
        d["n_" + k] = len(m.GetSubstructMatches(patt))
    try:
        d["np_score"] = float(npscorer.scoreMol(m, NPM))
    except Exception:
        d["np_score"] = np.nan
    d["morgan"] = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
    d["maccs"] = AllChem.GetMACCSKeysFingerprint(m)
    d["mol"] = m
    return d


def mcs_feats(a, b, timeout=8):
    for strict in (True, False):
        try:
            res = rdFMCS.FindMCS([a, b], ringMatchesRingOnly=strict, completeRingsOnly=strict,
                                 timeout=timeout, bondCompare=rdFMCS.BondCompare.CompareOrderExact)
            if res.numAtoms:
                return dict(mcs_atoms=res.numAtoms, mcs_bonds=res.numBonds, mcs_smarts=res.smartsString)
        except Exception:
            pass
    return dict(mcs_atoms=0, mcs_bonds=0, mcs_smarts="")


rows = []
for r in df.itertuples(index=False):
    dt, di = desc(r.t_smiles), desc(r.i_smiles)
    if dt is None or di is None:
        print("BAD SMILES", r.mid); continue
    out = dict(mid=r.mid)
    out["tan_morgan"] = float(DataStructs.TanimotoSimilarity(dt["morgan"], di["morgan"]))
    out["tan_maccs"] = float(DataStructs.TanimotoSimilarity(dt["maccs"], di["maccs"]))
    mf = mcs_feats(dt["mol"], di["mol"])
    nmin, nmax = min(dt["n_heavy"], di["n_heavy"]), max(dt["n_heavy"], di["n_heavy"])
    out.update(mcs_atoms=mf["mcs_atoms"], mcs_bonds=mf["mcs_bonds"], mcs_smarts=mf["mcs_smarts"],
               mcs_frac=round(mf["mcs_atoms"] / nmin, 4) if nmin else 0.0)
    out["d_heavy"] = di["n_heavy"] - dt["n_heavy"]
    out["d_rings"] = di["n_rings"] - dt["n_rings"]
    out["d_ring_atoms"] = di["n_ring_atoms"] - dt["n_ring_atoms"]
    out["same_ring_sizes"] = int(dt["ring_sizes"] == di["ring_sizes"])
    for k in ("n_pyranose", "n_furanose", "n_anomeric", "n_OH", "n_OMe", "n_C=O", "n_COOH", "n_COOR",
              "n_CON", "n_NH2", "n_NH", "n_N", "n_glycosidicO", "n_epoxide", "n_aromatic"):
        out[k + "_t"] = dt[k]; out[k + "_i"] = di[k]; out[k + "_d"] = di[k] - dt[k]
    for k in ("np_score", "tpsa", "clogp", "fsp3", "rot", "hbd", "hba"):
        out[k + "_t"] = float(dt[k]); out[k + "_i"] = float(di[k]); out[k + "_d"] = float(di[k] - dt[k])
    rows.append(out)

fd = pd.DataFrame(rows)
out = df.merge(fd, on="mid", how="left")
# formula delta string
def fdict(f):
    d = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(f)):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return d


def fdelta(ft, fi):
    a, b = fdict(ft), fdict(fi)
    els = sorted(set(a) | set(b), key=lambda e: (e not in ("C", "H"), e))
    parts = []
    for e in els:
        dv = b.get(e, 0) - a.get(e, 0)
        if dv:
            # delta of impostor relative to truth (truth -> impostor)
            parts.append(f"{e}{dv:+d}")
    return "".join(parts)


out["formula_delta_truth_to_impostor"] = [fdelta(t, i) for t, i in zip(out.t_formula, out.i_formula)]
out["formula_equal"] = (out.t_formula == out.i_formula).astype(int)
out["d_pop"] = out.i_pop - out.t_pop
out.to_parquet(W / "iso75_pairs.parquet", index=False)
out.drop(columns=["t_smiles", "i_smiles"]).to_csv(W / "iso75_pairs.csv", index=False)

print(out[["mid", "ship", "formula_equal", "formula_delta_truth_to_impostor", "tan_morgan", "tan_maccs",
           "mcs_atoms", "mcs_frac", "d_rings", "same_ring_sizes", "d_pop"]].head(80).to_string())
print("\nsaved", W / "iso75_pairs.parquet")
