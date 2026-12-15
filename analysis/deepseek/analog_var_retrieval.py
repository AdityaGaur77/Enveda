"""Variant retrieval: deployed library rules, keep 8 neighbours, optional [M+Na]+ entries.

Builds the notebook's consensus library once with _NNET_ADDUCTS as given, then runs the notebook's
spectra/edge code for the 2-adduct configuration and (optionally) for a 3-adduct configuration that
adds [M+Na]+.  Truth excluded by raw InChIKey-14 and by tautomer-canonical key, as in
analog_deployed.py.  Writes work/analog_var_neighbors_2ad.parquet and ..._3ad.parquet.

Usage: py -3.14 -X utf8 analysis/deepseek/analog_var_retrieval.py [--three] [--keep 8]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
CELL = WORK / "nnet_cell.py"


def notebook_nnet(adducts):
    """Exec the notebook's nnet cell head with the adduct list routed through _NNET_ADDUCTS."""
    src = CELL.read_text(encoding="utf-8")
    src = src.replace('str(adduct) not in ("[M+H]+", "[M-H]-")', "str(adduct) not in _NNET_ADDUCTS")
    src = src.split("\ndef run(")[0]
    ns = {"__name__": "nnet_cell"}
    exec(compile(src, "<nnet-cell>", "exec"), ns)
    ns["_NNET_ADDUCTS"] = tuple(adducts)
    ns["_NNET_MIN_FREE_GB"] = 0.05
    ns["_NNET_LIB_BATCH"] = 16384
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=8)
    ap.add_argument("--three", action="store_true", help="also score the 3-adduct ([M+Na]+ added) variant")
    a = ap.parse_args()

    t0 = time.time()
    ns = notebook_nnet(("[M+H]+", "[M-H]-", "[M+Na]+"))
    print("cell loaded", round(time.time() - t0, 1), "s", flush=True)

    pop = pd.read_parquet(WORK / "big_depth_population.parquet").set_index("key")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["molecule_id"] = sp.inchikey14.astype(str)
    test = sp.drop(columns=["inchikey14"])
    print("bench spectra", len(sp), "adducts", sp.adduct.value_counts().to_dict(), flush=True)

    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")

    def skey(smi):
        try:
            m = Chem.MolFromSmiles(str(smi))
            Chem.RemoveStereochemistry(m)
            m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
            return Chem.MolToInchiKey(m)[:14]
        except Exception:
            return ""

    print("loading 3-adduct library from train.parquet ...", flush=True)
    library, structures = ns["load_library"](ROOT / "data/train.parquet")
    print("library", {k: int(len(v["prec"])) for k, v in library.items()}, "structures", len(structures),
          round(time.time() - t0, 1), "s", flush=True)

    allowed = set(pop.index.astype(str))

    def run(adducts, tag):
        ns["_NNET_ADDUCTS"] = tuple(adducts)
        spectra = ns["build_spectra"](test, allowed)
        qa = pd.Series([a for m in spectra.values() for a in m]).value_counts().to_dict()
        print(tag, "query spectra", len(spectra), "/", len(allowed), "adducts", qa, flush=True)
        raw = ns["library_raw_edges"](spectra, library)
        edges = ns["select_library_edges"](raw, k=50)
        rows = []
        for key, cands in edges.items():
            san = str(pop.loc[key, "sanpier_key"]) if key in pop.index else ""
            kept = 0
            for ik, cos, dprec, qprec, lprec in cands:
                smi = structures.get(ik)
                if not smi:
                    continue
                if ik == key or skey(smi) == san:
                    continue
                rows.append(dict(key=key, sanpier_key=san, prank=kept + 1, libkey=ik, modcos=float(cos),
                                 delta=float(dprec), smiles=smi))
                kept += 1
                if kept >= a.keep:
                    break
        df = pd.DataFrame(rows)
        out = WORK / ("analog_var_neighbors_%s.parquet" % tag)
        df.to_parquet(out, index=False)
        print(tag, "rows", len(df), "molecules", df.key.nunique(), "prank counts",
              df.prank.value_counts().sort_index().to_dict(), "->", out, flush=True)
        return df

    run(("[M+H]+", "[M-H]-"), "2ad")
    if a.three:
        run(("[M+H]+", "[M-H]-", "[M+Na]+"), "3ad")
    print("wall", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
