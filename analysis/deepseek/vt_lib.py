"""Shared library for the class-3 / VT offline audit (analysis/deepseek/).

Everything reads from the local repo only. Python: py -3.14 -X utf8 (torch CPU + rdkit).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = r"C:/Users/adity/Downloads/Enveda"
V4B = os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-v4b-models", "code")
V2POOL = os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-v2-pool")
OUT = os.path.join(ROOT, "analysis", "deepseek", "out_class3")
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, V4B)
from casmi import chem  # noqa: E402
from casmi import derive as D  # noqa: E402

# ---------------------------------------------------------------- transforms
def transform_table():
    """[(name, fwd_smarts, delta_dict, inv_smarts)] in casmi.derive order + gen_reach2 extras."""
    table = []
    for name, (smarts, delta) in D._TRANSFORMS.items():
        a, b = smarts.split(">>")
        table.append((name, smarts, delta, f"{b}>>{a}"))
    # gen_reach2 extras (missing from the VT table)
    new = {
        "fluoro_c": ("[c;H1:1]>>[c:1]F", dict(F=1, H=-1)),
        "bromo_c": ("[c;H1:1]>>[c:1]Br", dict(Br=1, H=-1)),
        "thiol_to_OH": ("[C:1][SH]>>[C:1]O", dict(S=-1, O=1)),
        "OH_to_thiol": ("[C:1][OH]>>[C:1]S", dict(S=1, O=-1)),
        "acid_to_amide": ("[C:1](=O)[OH]>>[C:1](=O)N", dict(N=1, H=1, O=-1)),
        "amide_to_acid": ("[C:1](=O)[NH2]>>[C:1](=O)O", dict(N=-1, H=-1, O=1)),
    }
    for k in range(1, 17):
        new[f"end_ext_{k}"] = (f"[CH3:1]-[!R:2]>>[CH3:1]{'C' * k}[*:2]", dict(C=k, H=2 * k))
        new[f"end_con_{k}"] = ("[CH3:1]" + "[CH2;!R]" * k + "-[!R:2]>>[CH3:1][*:2]", dict(C=-k, H=-2 * k))
    for name, (smarts, delta) in new.items():
        a, b = smarts.split(">>")
        table.append((name, smarts, delta, f"{b}>>{a}"))
    return table


_TABLE = None
_RXN = {}


def table():
    global _TABLE
    if _TABLE is None:
        _TABLE = transform_table()
    return _TABLE


def rxn(smarts):
    if smarts not in _RXN:
        _RXN[smarts] = AllChem.ReactionFromSmarts(smarts)
    return _RXN[smarts]


def canon(mol, strip_stereo=True):
    try:
        Chem.SanitizeMol(mol)
        if strip_stereo:
            Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def canon_smiles(smi, strip_stereo=True):
    m = Chem.MolFromSmiles(smi)
    return canon(m, strip_stereo) if m is not None else None


def run_one(mol, smarts, max_products=64):
    """Products (canonical smiles) of one reaction on one molecule."""
    out = []
    try:
        prods = rxn(smarts).RunReactants((mol,))
    except Exception:
        return out
    seen = set()
    for p in prods:
        s = canon(p[0])
        if s and s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= max_products:
                break
    return out


# ---------------------------------------------------------------- pools
def load_pool():
    pm = pd.read_parquet(os.path.join(V2POOL, "pool_meta.parquet"))
    return pm


def build_canon_sets(pm):
    """canon(no-stereo) smiles -> list of score_keys; plus mass array."""
    import multiprocessing as mp

    smiles = pm.smiles.values
    with mp.Pool(min(12, os.cpu_count() or 4)) as p:
        cs = p.map(canon_smiles, smiles, chunksize=2000)
    d = {}
    for c, k in zip(cs, pm.key.values):
        if c is None:
            continue
        d.setdefault(c, []).append(k)
    return d


def keys_of(d, csmi):
    return d.get(csmi, ())


# ---------------------------------------------------------------- bench
def load_bench():
    b = json.load(open(os.path.join(ROOT, "work", "isobench", "bench.json"), encoding="utf-8"))
    return b


def ik14_plain(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        return None


_TTE = None


def score_key(smi):
    global _TTE
    if _TTE is None:
        _TTE = rdMolStandardize.TautomerEnumerator()
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        return Chem.MolToInchiKey(_TTE.Canonicalize(m))[:14]
    except Exception:
        return None
