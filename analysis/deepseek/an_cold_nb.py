"""AN-COLD: deployed-variant retrieval on a COLD library (a filtered train.parquet).

Same code path as analog_deployed.py; only the library file and output differ:
  * `load_library(<cold train>)` consensus spectra per (inchikey14, adduct), 8 rows merged,
    [M+H]+ / [M-H]- only, top 120 bins, sqrt + L2, precursor region dropped
  * `build_spectra` query spectra from every bench test row of the group
  * `library_raw_edges` (tau 0.6, top_m 100) + select top 50, keep 5
Truth excluded by raw InChIKey-14 and by canonical re-key, as before.  The cold library has no
enveda-180 rows at all, so the truth's own key is absent by construction and the exclusion cannot
matter; the canonical exclusion still removes re-keyed copies.

Run: py -3.14 -X utf8 analysis/deepseek/an_cold_nb.py --train work/an_cold/train_no_enveda.parquet \
        --out an_cold_enveda_neighbors.parquet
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
KEEP = 5


def notebook_nnet():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    head = cell.split("\ndef run(")[0]
    ns = {"__name__": "nnet_cell"}
    exec(compile(head, "<nnet-cell>", "exec"), ns)
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(WORK / "an_cold/train_no_enveda.parquet"))
    ap.add_argument("--out", default="an_cold_enveda_neighbors.parquet")
    a = ap.parse_args()
    t0 = time.time()
    ns = notebook_nnet()
    print("nnet cell loaded", round(time.time() - t0, 1), "s  functions:",
          [k for k in ("build_spectra", "load_library", "library_raw_edges", "select_library_edges") if k in ns], flush=True)
    ns["_NNET_MIN_FREE_GB"] = 0.05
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

    print("loading COLD library from", a.train, flush=True)
    library, structures = ns["load_library"](a.train)
    print("library", {x: int(len(library[x]["prec"])) for x in library}, "structures", len(structures),
          round(time.time() - t0, 1), "s", flush=True)

    allowed = set(pop.index.astype(str))
    spectra = ns["build_spectra"](test, allowed)
    print("query spectra", len(spectra), "/", len(allowed),
          "adducts", pd.Series([x for m in spectra.values() for x in m]).value_counts().to_dict(), flush=True)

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
    df.to_parquet(WORK / a.out, index=False)
    print("\nrows", len(df), "molecules", df.key.nunique(), "/", len(pop))
    print("top-1 modcos quantiles", df[df.prank == 1].modcos.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).to_dict())
    print("prank counts", df.prank.value_counts().sort_index().to_dict())
    print("molecules with <5 neighbours:", int((df.groupby("key").size() < 5).sum()))
    print("wall", round(time.time() - t0, 1), "s ->", WORK / a.out)


if __name__ == "__main__":
    main()
