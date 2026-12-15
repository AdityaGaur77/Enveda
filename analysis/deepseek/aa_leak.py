"""Check 1: recompute the competition metric identity for truth vs every neighbour,
and normalize salts / charges / isotopes / multi-component SMILES / tautomers that the
author's exclusion (raw key + stereo-stripped tautomer-canonical InChIKey-14) may miss.

Metric identity (frozen notebook f47.py):
    (canonicalize_smiles_to_ik14(smiles), heavy_atom_composition(smiles))
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

TE = rdMolStandardize.TautomerEnumerator()
UNCH = rdMolStandardize.Uncharger()


def canon_ik14(s):
    if not isinstance(s, str):
        return None
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        m = TE.Canonicalize(m)
        return Chem.MolToInchiKey(m)[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def heavy_comp(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return None
    d = {}
    for a in m.GetAtoms():
        if a.GetSymbol() != "H":
            d[a.GetSymbol()] = d.get(a.GetSymbol(), 0) + 1
    return tuple(sorted(d.items()))


def metric_identity(s):
    k = canon_ik14(s)
    return (k, heavy_comp(s)) if k else None


def parent_ik14(s):
    if not isinstance(s, str):
        return None
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        m = Chem.RemoveHs(m)
        Chem.RemoveStereochemistry(m)
        rw = Chem.RWMol(m)
        for a in rw.GetAtoms():
            a.SetIsotope(0)
            if a.GetFormalCharge():
                a.SetFormalCharge(0)
                a.SetNumExplicitHs(0)
                a.SetNoImplicit(False)
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        try:
            m = rdMolStandardize.FragmentParent(m)
        except Exception:
            pass
        try:
            m = UNCH.uncharge(m)
        except Exception:
            pass
        m = TE.Canonicalize(m)
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def flags(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return dict(comp=0, charged=0, isotope=0)
    return dict(comp=int(len(Chem.GetMolFrags(m)) > 1),
                charged=int(any(a.GetFormalCharge() for a in m.GetAtoms())),
                isotope=int(any(a.GetIsotope() for a in m.GetAtoms())))


pop = pd.read_parquet(W / "big_depth_population.parquet")
keys = pd.read_parquet(ROOT / "work/siteloc/keys.parquet")
ksmi = dict(zip(keys.key.astype(str), keys.smiles.astype(str)))
need = set(pop.key.astype(str))
print("need", len(need), "have in siteloc", len(need & set(ksmi)))
# fill missing truth smiles from train.parquet in batches
missing = need - set(ksmi)
if missing:
    f = pq.ParquetFile(ROOT / "data/train.parquet")
    got = 0
    for batch in f.iter_batches(batch_size=50000, columns=["inchikey14", "normalized_smiles"]):
        df = batch.to_pandas()
        df = df[df.inchikey14.astype(str).isin(missing)]
        for k, s in zip(df.inchikey14.astype(str), df.normalized_smiles.astype(str)):
            if k not in ksmi:
                ksmi[k] = s
                got += 1
        if got >= len(missing):
            break
    print("filled", got, "still missing", len(missing - set(ksmi)))

nb = pd.read_parquet(W / "analog_neighbors.parquet")

rows = []
truth_key_eq = []
truth_key_eq_san = []
for r in pop.itertuples(index=False):
    k = str(r.key)
    san = str(r.sanpier_key)
    ts = ksmi.get(k)
    if ts is None:
        print("no truth smiles", k)
        continue
    t_key = canon_ik14(ts)
    t_par = parent_ik14(ts)
    t_met = metric_identity(ts)
    truth_key_eq.append(t_key == k)
    truth_key_eq_san.append(t_key == san)
    g = nb[nb.key.astype(str) == k]
    n_same_metric = n_same_canon_key = n_same_parent = 0
    for x in g.itertuples(index=False):
        s = str(x.smiles)
        identity = metric_identity(s)
        ck = canon_ik14(s)
        pk = parent_ik14(s)
        f = flags(s)
        same_metric = identity is not None and identity == t_met
        same_canon_key = ck is not None and ck == t_key
        same_san = ck is not None and ck == san
        same_parent = pk is not None and pk == t_par
        n_same_metric += same_metric
        n_same_canon_key += same_canon_key
        n_same_parent += same_parent
        if same_metric or same_canon_key or same_parent:
            rows.append(dict(key=k, prank=int(x.prank), modcos=float(x.modcos),
                             libkey=str(x.libkey), same_metric=bool(same_metric),
                             same_canon_key=bool(same_canon_key), same_parent=bool(same_parent),
                             same_sanpier=bool(same_san), comp=f["comp"], charged=f["charged"],
                             isotope=f["isotope"], ts=ts, ns=s))
    if n_same_metric or n_same_canon_key or n_same_parent:
        print("HIT", k, "metric", n_same_metric, "canon_key", n_same_canon_key,
              "parent", n_same_parent, "of", len(g))

print("\ntruth canonical key == library key:", sum(truth_key_eq), "/", len(truth_key_eq))
print("truth canonical key == population sanpier key:", sum(truth_key_eq_san), "/", len(truth_key_eq_san))

d = pd.DataFrame(rows)
print("\nleak rows", len(d))
if len(d):
    print(d.to_string())
    print("\nkeys with exact metric identity neighbour:", d[d.same_metric].key.nunique())
    print("keys with same canonical key neighbour:", d[d.same_canon_key].key.nunique())
    print("keys with same desalted/uncharged/tautomer parent:", d[d.same_parent].key.nunique())

allf = pd.DataFrame([flags(s) for s in nb.smiles.astype(str).unique()])
print("\nneighbour SMILES with >1 fragment:", int(allf["comp"].sum()), "/", len(allf))
print("neighbour SMILES charged:", int(allf["charged"].sum()))
print("neighbour SMILES isotopic:", int(allf["isotope"].sum()))
d.to_parquet(W / "aa_leak.parquet", index=False)
