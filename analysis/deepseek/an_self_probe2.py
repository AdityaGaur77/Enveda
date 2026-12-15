"""Probe 2: query-query modified-cosine graph on the big_depth bench (100 queries).

Uses the notebook's own build_spectra + build_graph + modified_cosine, exactly the test-test graph the
pipeline can build from test.parquet. Reports edge counts/degree at the notebook tau and the structural
distance (Morgan r2 Tanimoto) between the two truths on each edge, to see whether the bench has
test-to-test analogue clusters at all.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
import analog_deployed as ad
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
WORK = ROOT / "analysis/deepseek/work"

ns = ad.notebook_nnet()
ns["_NNET_MIN_FREE_GB"] = 0.05
print("loaded nnet head", [k for k in ("build_spectra", "build_graph", "modified_cosine") if k in ns])

pop = pd.read_parquet(WORK / "big_depth_population.parquet")
sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
sp = sp[["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].copy()
sp["molecule_id"] = sp.inchikey14.astype(str)
test = sp.drop(columns=["inchikey14"])
allowed = set(pop.key.astype(str))
spectra = ns["build_spectra"](test, allowed)
print("queries with spectra", len(spectra), "/", len(allowed),
      "adducts", pd.Series([a for m in spectra.values() for a in m]).value_counts().to_dict())

keys = pd.read_parquet(ROOT / "work/siteloc/keys.parquet")
ksmi = dict(zip(keys.key.astype(str), keys.smiles.astype(str)))
print("truth smiles", sum(k in ksmi for k in allowed), "/", len(allowed))

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return gen.GetFingerprintAsNumPy(m)


TF = {k: fp(ksmi[k]) for k in allowed if k in ksmi}


def tan(a, b):
    fa, fb = TF.get(a), TF.get(b)
    if fa is None or fb is None:
        return float("nan")
    i = float(fa @ fb)
    return i / (fa.sum() + fb.sum() - i + 1e-9)


rows = []
ids = sorted(spectra)
for i, l in enumerate(ids):
    for r in ids[i + 1:]:
        best = None
        for add in sorted(set(spectra[l]) & set(spectra[r])):
            c, n = ns["modified_cosine"](spectra[l][add], spectra[r][add])
            if n >= 6 and (best is None or c > best):
                best = c
        if best is not None:
            rows.append(dict(a=l, b=r, cos=best, tan=tan(l, r)))
g = pd.DataFrame(rows)
print("pairs scored", len(ids) * (len(ids) - 1) // 2, "with any value", len(g))
for tau in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    e = g[g.cos >= tau]
    deg = pd.concat([e.a, e.b]).value_counts()
    print(f"tau {tau}: edges {len(e)}  queries covered {len(deg)}/100  "
          f"median edge tan {e.tan.median() if len(e) else float('nan'):.3f}  "
          f"edges with tan>=0.4 {(e.tan >= 0.4).sum() if len(e) else 0}")

print("\ncos distribution over pairs with cos>0.2:")
print(g[g.cos > 0.2].cos.describe().round(3).to_string())
print("\ntop 25 edges by cos")
print(g.sort_values("cos", ascending=False).head(25).to_string(index=False))
mx = g.groupby("a").cos.max()
print("\nper-query max pair cos")
print(mx.describe().round(3).to_string())
print("queries with max cos >= 0.6:", int((mx >= 0.6).sum()), " >=0.7:", int((mx >= 0.7).sum()))
