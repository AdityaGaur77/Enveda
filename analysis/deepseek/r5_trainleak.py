"""Canonical (competition score_key) keys for every structure in data/train.parquet.

The raw `inchikey14` filter is insufficient: 39/200 external-library queries differ from a train
structure only by tautomer representation, so their score_key (tautomer-canonical InChIKey14) IS a
train raw key. This script builds the canonical train key set used as the leak wall.

Output: work/r5_train_scorekeys.parquet (inchikey14, smiles, skey)
"""
import sys, time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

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


def key_of(args):
    ik, smi = args
    Chem = _W["Chem"]
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return ik, ""
        try:
            k = Chem.MolToInchiKey(_W["te"].Canonicalize(mol))
        except Exception:
            k = Chem.MolToInchiKey(mol)
        return ik, k[:14]
    except Exception:
        return ik, ""


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t = pq.read_table(R / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
    df = t.to_pandas()
    df["inchikey14"] = df.inchikey14.astype(str)
    df = df.drop_duplicates("inchikey14")
    print("unique train keys", len(df), flush=True)
    args = [(str(a), str(b)) for a, b in zip(df.inchikey14, df.normalized_smiles)]
    t0 = time.time()
    with Pool(nw, initializer=_init) as P:
        res = list(P.imap_unordered(key_of, args, chunksize=128))
    out = pd.DataFrame(res, columns=["inchikey14", "skey"])
    out.to_parquet(WORK / "r5_train_scorekeys.parquet")
    print("done %.1f s  empty %d" % (time.time() - t0, int((out.skey == "").sum())))


if __name__ == "__main__":
    main()
