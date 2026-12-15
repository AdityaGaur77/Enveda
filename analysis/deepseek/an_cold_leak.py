"""Leak check for the cold neighbour lists: competition metric identity vs the truth.

Same identity as the frozen competition cell f47: (canonical_ik14, heavy_atom_composition), plus the
author's exclusion (raw InChIKey-14 and stereo-stripped tautomer-canonical key) and a desalted/uncharged
parent key.  The cold library has no enveda-180 rows, but an analogue could still be the truth itself
deposited by another lab, so this is checked explicitly.
"""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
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
    try:
        m = Chem.MolFromSmiles(s)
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
        return Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    except Exception:
        return None


pop = pd.read_parquet(W / "big_depth_population.parquet")
keys = pd.read_parquet(ROOT / "work/siteloc/keys.parquet")
ksmi = dict(zip(keys.key.astype(str), keys.smiles.astype(str)))
missing = set(pop.key.astype(str)) - set(ksmi)
if missing:
    for batch in pq.ParquetFile(ROOT / "data/train.parquet").iter_batches(
            batch_size=50000, columns=["inchikey14", "normalized_smiles"]):
        df = batch.to_pandas()
        df = df[df.inchikey14.astype(str).isin(missing)]
        for k, s in zip(df.inchikey14.astype(str), df.normalized_smiles.astype(str)):
            ksmi.setdefault(k, s)
        if not (missing - set(ksmi)):
            break
print("truth smiles available", sum(str(k) in ksmi for k in pop.key), "/", len(pop))

truth = {}
for r in pop.itertuples(index=False):
    s = ksmi.get(str(r.key))
    if s:
        truth[str(r.key)] = dict(metric=metric_identity(s), canon=canon_ik14(s),
                                 parent=parent_ik14(s), san=str(r.sanpier_key))

for name in ("an_cold_enveda_neighbors.parquet", "an_cold2_neighbors.parquet"):
    nb = pd.read_parquet(W / name)
    hits = dict(same_metric=0, same_canon=0, same_parent=0, same_san=0, raw_key=0)
    rows = []
    for r in nb.itertuples(index=False):
        k = str(r.key)
        s = str(r.smiles)
        t = truth.get(k)
        if t is None:
            continue
        ck, pk, mi = canon_ik14(s), parent_ik14(s), metric_identity(s)
        h = dict(key=k, prank=int(r.prank), libkey=str(r.libkey),
                 same_metric=bool(mi == t["metric"]), same_canon=bool(ck == t["canon"]),
                 same_parent=bool(pk == t["parent"]), same_san=bool(ck == t["san"]),
                 raw_key=bool(str(r.libkey) == k))
        for x in hits:
            hits[x] += int(h[x])
        if any(h[x] for x in ("same_metric", "same_canon", "same_parent", "raw_key")):
            rows.append(h)
    print("=" * 70)
    print(name, "neighbours", len(nb), "queries", nb.key.nunique())
    print("  hits:", hits)
    if rows:
        print(pd.DataFrame(rows).to_string())
    else:
        print("  no identity / canonical / parent / raw-key hits")
