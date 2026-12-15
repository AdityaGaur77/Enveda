"""Tautomer-canonical InChIKey14 (competition score_key) for every unique candidate SMILES.

Score key = TautomerEnumerator().Canonicalize(mol) -> MolToInchiKey -> first 14 chars,
the exact definition in ext/ahmedberatozer__casmi26-v4b-models/code/casmi/chem.py.
Fallback to raw MolToInchiKey[:14] when canonicalization fails.

Usage: python analysis/deepseek/r5_keys.py [workers]
Output: work/r5_scorekeys.parquet (smiles, skey, secs)
"""
import sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = R / "analysis/deepseek/work"
_W = {}


def _init():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    _W["Chem"] = Chem
    _W["te"] = rdMolStandardize.TautomerEnumerator()
    _W["te"].SetMaxTautomers(64)
    _W["te"].SetMaxTransforms(256)


def key_of(smi):
    Chem = _W["Chem"]
    t0 = time.time()
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return smi, "", round(time.time() - t0, 3)
        try:
            k = Chem.MolToInchiKey(_W["te"].Canonicalize(mol))
        except Exception:
            k = Chem.MolToInchiKey(mol)
        if not k:
            k = Chem.MolToInchiKey(mol)
        return smi, k[:14], round(time.time() - t0, 3)
    except Exception:
        return smi, "", round(time.time() - t0, 3)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("workers", nargs="?", type=int, default=8)
    ap.add_argument("--extra", default="")  # comma list of parquet files with a `smiles` column
    a = ap.parse_args()
    cand = pd.read_parquet(WORK / "r5_pool_cands.parquet", columns=["smiles"])
    q = pd.read_parquet(WORK / "r5_queries.parquet", columns=["key", "smiles"])
    smis = set(cand.smiles.astype(str)) | set(q.smiles.astype(str))
    old = None
    if a.extra:
        for f in a.extra.split(","):
            smis |= set(pd.read_parquet(WORK / f, columns=["smiles"]).smiles.astype(str))
        if (WORK / "r5_scorekeys.parquet").is_file():
            old = pd.read_parquet(WORK / "r5_scorekeys.parquet")
            smis -= set(old.smiles.astype(str))
    smis = sorted(smis)
    print("unique smiles to key", len(smis), "workers", a.workers, flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=_init) as P:
        res = list(P.imap_unordered(key_of, smis, chunksize=64))
    df = pd.DataFrame(res, columns=["smiles", "skey", "secs"])
    if old is not None:
        df = pd.concat([old[["smiles", "skey"]], df[["smiles", "skey"]]], ignore_index=True)
    df.to_parquet(WORK / "r5_scorekeys.parquet")
    dt = time.time() - t0
    print("done %.1f s  %.1f ms/mol" % (dt, 1000 * dt / max(len(smis), 1)))
    print("rows", len(df), "empty keys", int((df.skey == "").sum()))


if __name__ == "__main__":
    main()
