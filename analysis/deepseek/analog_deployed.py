"""Deployed-variant retrieval: the notebook's own library rules, on the big_depth bench.

Uses the *deployed* choices, not the bench's:
  * `load_library` consensus spectra per (inchikey14, adduct), 8 rows merged, [M+H]+ / [M-H]- only,
    top 120 bins, sqrt + L2, precursor region dropped   (bench: <=3 spectra per key+adduct, 10 adducts, top 30)
  * `build_spectra` query spectra from every test row of the group (bench: 3 largest single spectra)
  * `library_raw_edges` (tau 0.6, top_m 100) + `select_library_edges`, exact modified cosine with
    lossless sparse prefilter

Truth excluded by raw InChIKey-14 and by canonical (tautomer/stereo) re-key, exactly as
analog_neighbors.py did.  Output: work/analog_deployed_neighbors.parquet (one row per kept neighbour),
with the same columns analog_bench consumes (key, smiles, modcos).

Run: py -3.14 -X utf8 analysis/deepseek/analog_deployed.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
KEEP = 5


def notebook_nnet():
    """Exec the notebook's nnet cell up to `def run(`, i.e. the library + scoring helpers only."""
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    head = cell.split("\ndef run(")[0]
    ns = {"__name__": "nnet_cell"}
    exec(compile(head, "<nnet-cell>", "exec"), ns)
    return ns


def main():
    t0 = time.time()
    ns = notebook_nnet()
    print("nnet cell loaded", round(time.time() - t0, 1), "s  functions:",
          [k for k in ("build_spectra", "load_library", "library_raw_edges", "select_library_edges") if k in ns], flush=True)
    ns["_NNET_MIN_FREE_GB"] = 0.05      # local box is tight; the Kaggle run has 13 GB free
    ns["_NNET_LIB_BATCH"] = 16384

    pop = pd.read_parquet(WORK / "big_depth_population.parquet").set_index("key")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["molecule_id"] = sp.inchikey14.astype(str)
    test = sp.drop(columns=["inchikey14"])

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

    print("loading deployed library from train.parquet ...", flush=True)
    library, structures = ns["load_library"](ROOT / "data/train.parquet")
    print("library", {a: int(len(library[a]["prec"])) for a in library}, "structures", len(structures),
          round(time.time() - t0, 1), "s", flush=True)

    allowed = set(pop.index.astype(str))
    spectra = ns["build_spectra"](test, allowed)
    print("query spectra", len(spectra), "/", len(allowed),
          "adducts", pd.Series([a for m in spectra.values() for a in m]).value_counts().to_dict(), flush=True)

    print("raw edges ...", flush=True)
    raw = ns["library_raw_edges"](spectra, library)
    print("raw edges", len(raw), round(time.time() - t0, 1), "s", flush=True)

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
            if kept >= KEEP:
                break
    df = pd.DataFrame(rows)
    df.to_parquet(WORK / "analog_deployed_neighbors.parquet", index=False)
    print("\nrows", len(df), "molecules", df.key.nunique(), "/", len(pop))
    print("top-1 modcos quantiles", df[df.prank == 1].modcos.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).to_dict())
    print("prank counts", df.prank.value_counts().sort_index().to_dict())
    print("molecules with <5 neighbours:", int((df.groupby("key").size() < 5).sum()))
    print("wall", round(time.time() - t0, 1), "s ->", WORK / "analog_deployed_neighbors.parquet")


if __name__ == "__main__":
    main()
