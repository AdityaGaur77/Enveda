"""AN-SELF: the test-test modified-cosine graph on the bench, cached.

Uses the notebook's build_spectra + modified_cosine over every pair of the 100 bench queries,
same-adduct only, >=6 matched peaks (the build_graph rule), best cosine across shared adducts.
Saves work/an_self/pairs.parquet (a, b, cos).
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
import analog_deployed as ad

WORK = ROOT / "analysis/deepseek/work"


def main():
    t0 = time.time()
    ns = ad.notebook_nnet()
    ns["_NNET_MIN_FREE_GB"] = 0.05
    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["molecule_id"] = sp.inchikey14.astype(str)
    allowed = set(pop.key.astype(str))
    spectra = ns["build_spectra"](sp.drop(columns=["inchikey14"]), allowed)
    ids = sorted(spectra)
    rows = []
    for i, l in enumerate(ids):
        for r in ids[i + 1:]:
            best = None
            for add in sorted(set(spectra[l]) & set(spectra[r])):
                c, n = ns["modified_cosine"](spectra[l][add], spectra[r][add])
                if n >= 6 and (best is None or c > best):
                    best = c
            if best is not None:
                rows.append(dict(a=l, b=r, cos=float(best)))
    df = pd.DataFrame(rows)
    df.to_parquet(WORK / "an_self" / "pairs.parquet", index=False)
    print("pairs", len(df), "queries with spectra", len(ids), "edges>=0.5", int((df.cos >= 0.5).sum()),
          "edges>=0.6", int((df.cos >= 0.6).sum()), "wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
