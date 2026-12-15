"""Canonical train keys restricted to the formulas of the external-library population.

A tautomer-canonical key preserves the molecular formula, so a train structure can only collide
with a query if its formula is one of the query formulas. This keeps the job to the drug/NP-like
subset of train.parquet instead of all 2.5 M rows.

Output: work/r5_train_scorekeys.parquet
"""
import sys, time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

R = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = R / "analysis/deepseek/work"


def _init():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    global _C, _TE
    _C = Chem
    _TE = rdMolStandardize.TautomerEnumerator()
    _TE.SetMaxTautomers(64)
    _TE.SetMaxTransforms(256)


def key_of(args):
    ik, smi = args
    try:
        m = _C.MolFromSmiles(smi)
        if m is None:
            return ik, ""
        try:
            return ik, _C.MolToInchiKey(_TE.Canonicalize(m))[:14]
        except Exception:
            return ik, _C.MolToInchiKey(m)[:14]
    except Exception:
        return ik, ""


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    sp = pd.read_parquet(WORK / "r5_spectra.parquet", columns=["formula"])
    forms = set(sp.formula.astype(str))
    print("population formulas", len(forms), flush=True)
    t = pq.read_table(R / "data/train.parquet", columns=["inchikey14", "normalized_smiles", "molecular_formula"])
    df = t.to_pandas()
    df = df[df.molecular_formula.astype(str).isin(forms)]
    df["inchikey14"] = df.inchikey14.astype(str)
    df = df.drop_duplicates("inchikey14")
    print("train rows in those formulas", len(df), flush=True)
    args = [(str(a), str(b)) for a, b in zip(df.inchikey14, df.normalized_smiles)]
    t0 = time.time()
    out = []
    with Pool(nw, initializer=_init) as P:
        for i, r in enumerate(P.imap_unordered(key_of, args, chunksize=8)):
            out.append(r)
            if (i + 1) % 5000 == 0:
                print("  %d/%d  %.0fs" % (i + 1, len(args), time.time() - t0), flush=True)
    o = pd.DataFrame(out, columns=["inchikey14", "skey"])
    o.to_parquet(WORK / "r5_train_scorekeys.parquet")
    print("done %.1f s  empty %d" % (time.time() - t0, int((o.skey == "").sum())))


if __name__ == "__main__":
    main()
