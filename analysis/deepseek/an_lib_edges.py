"""Neighbour lists for the big_depth bench against each analogue-library variant.

Variants (library = parts from an_lib_build.py):
    warm_train      train.parquet consensus only                 (the shipped library; must reproduce
                                                                  analog_deployed_w4.json = +0.0775)
    warm_train_ext  train + extlibA(GNPS full, NIST-free) + MassBank-harmonized
    cold_train      train without every enveda-180 row
    cold_train_ext  cold train + the two external files
    cold_ext        the two external files only

Retrieval is the notebook's (`library_raw_edges` tau .6, top 100 prefilter, >=6 matches, exact modified
cosine) at k=5, truth excluded by InChIKey-14 and by canonical tautomer/stereo re-key, exactly as
analog_deployed.py.  Writes work/anlib/nb_<variant>.parquet.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = ROOT / "analysis/deepseek/work"
OUT = WORK / "anlib"
KEEP = 5
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
from an_lib_build import ADDUCTS, load_part, merge, notebook_nnet  # noqa: E402

VARIANTS = {
    "warm_train": ["train_full"],
    "warm_train_ext": ["train_full", "ext"],
    "cold_train": ["train_cold"],
    "cold_train_ext": ["train_cold", "ext"],
    "cold_ext": ["ext"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args()
    ns = notebook_nnet()
    ns["_NNET_MIN_FREE_GB"] = 0.05

    pop = pd.read_parquet(WORK / "big_depth_population.parquet").set_index("key")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["molecule_id"] = sp.inchikey14.astype(str)
    test = sp.drop(columns=["inchikey14"])
    allowed = set(pop.index.astype(str))
    spectra = ns["build_spectra"](test, allowed)
    print("query spectra", len(spectra), "/", len(allowed), flush=True)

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

    for name in a.variants.split(","):
        t0 = time.time()
        parts = [load_part(p) for p in VARIANTS[name]]
        library, structures = merge(parts)
        del parts
        print(f"[{name}] library groups " + str({ad: len(library[ad]["prec"]) for ad in ADDUCTS})
              + f" structures {len(structures)} {time.time() - t0:.0f}s", flush=True)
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
                if kept >= KEEP:
                    break
        df = pd.DataFrame(rows, columns=["key", "sanpier_key", "prank", "libkey", "modcos", "delta", "smiles"])
        df.to_parquet(OUT / f"nb_{name}.parquet", index=False)
        q = df[df.prank == 1].modcos.quantile([.1, .25, .5, .75, .9]).round(3).to_dict() if len(df) else {}
        print(f"[{name}] raw {len(raw)} rows {len(df)} molecules {df.key.nunique() if len(df) else 0}/{len(pop)} "
              f"with5 {int((df.groupby('key').size() >= 5).sum()) if len(df) else 0} top1cos {q} "
              f"{time.time() - t0:.0f}s", flush=True)
        json.dump(dict(variant=name, parts=VARIANTS[name],
                       groups={ad: int(len(library[ad]["prec"])) for ad in ADDUCTS},
                       structures=len(structures), raw_edges=len(raw), rows=len(df),
                       molecules=int(df.key.nunique()), with5=int((df.groupby('key').size() >= 5).sum()),
                       top1_modcos_quantiles=q, wall_s=round(time.time() - t0, 1)),
                  open(OUT / f"stats_{name}.json", "w"), indent=1)
        del library, structures, raw, edges


if __name__ == "__main__":
    main()
