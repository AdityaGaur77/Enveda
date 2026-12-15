"""Select clean extra queries (beyond those already scored) from the external-library population.

Leak wall: raw inchikey14 and tautomer-canonical score_key both absent from train.parquet
(both the raw train key set and the canonical train key set computed by r5_trainleak.py).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = R / "analysis/deepseek/work"
N_EXTRA = 46


def main():
    sp = pd.read_parquet(WORK / "r5_spectra.parquet")
    sp["key"] = sp.key.astype(str)
    g = sp.groupby("key").agg(smiles=("smiles", "first"), formula=("formula", "first"),
                              exact_mass=("exact_mass", "first"), adduct=("adduct", lambda x: ";".join(sorted(set(x)))),
                              instrument=("instrument", "first"), n_spec=("n_peaks", "size")).reset_index()
    g["neutral"] = g.exact_mass

    tr = pd.read_parquet(WORK / "r5_train_scorekeys.parquet")
    train_raw = set(tr.inchikey14.astype(str))
    train_can = set(tr.skey.astype(str)) - {""}

    # canonical keys for population SMILES not already in the map
    km = pd.read_parquet(WORK / "r5_scorekeys.parquet")
    have = dict(zip(km.smiles.astype(str), km.skey.astype(str)))
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(64)
    todo = [s for s in g.smiles.astype(str).unique() if s not in have]
    for s in todo:
        m = Chem.MolFromSmiles(s)
        if m is None:
            have[s] = ""
            continue
        try:
            have[s] = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
        except Exception:
            have[s] = Chem.MolToInchiKey(m)[:14]
    g["truth_skey"] = [have.get(s, "") or "" for s in g.smiles.astype(str)]
    g["leak_raw"] = g.key.isin(train_raw)
    g["leak_can"] = g.truth_skey.isin(train_can) | (g.truth_skey == "")
    g["leak"] = g.leak_raw | g.leak_can
    print("population", len(g), "leak raw", int(g.leak_raw.sum()), "leak canonical", int(g.leak_can.sum()),
          "clean", int((~g.leak).sum()))

    done = set()
    for f in ("r5_keys150.txt", "r5_keys_deep.txt"):
        p = WORK / f
        if p.is_file():
            done |= set(p.read_text().split())
    cand = g[(~g.leak) & (~g.key.isin(done))].copy()
    qtof = cand.instrument.astype(str).str.lower().str.contains("qtof|q-tof|timstof")
    cand = pd.concat([cand[qtof], cand[~qtof]]).drop_duplicates("key")
    sel = cand.head(N_EXTRA)
    q = sel[["key", "smiles", "formula", "exact_mass", "neutral", "adduct", "instrument", "n_spec"]].copy()
    q.to_parquet(WORK / "r5_extra_queries.parquet")
    open(WORK / "r5_keys_extra.txt", "w").write("\n".join(q.key.astype(str)))
    print("extra queries", len(q), "qtof", int(q.instrument.astype(str).str.lower().str.contains("qtof|q-tof|timstof").sum()))
    print(q.head(5).to_string())


if __name__ == "__main__":
    main()
