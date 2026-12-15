"""Confirm the 9 no-monomer windows: their adduct mix, and the saturation mechanism."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
b["usable"] = b.formula_scores.apply(lambda d: any(float(v) > -0.5 for v in d.values()))
bad = set(b.loc[~b.usable, "key"])
sp = pd.read_parquet(W / "big_depth_tims_spectra.parquet")
sp["inchikey14"] = sp.inchikey14.astype(str)
sub = sp[sp.inchikey14.isin(bad)]
print("adducts for the 9 no-monomer windows:")
print(sub.adduct.value_counts().to_string())
print("\nspectra per key:", sub.groupby("inchikey14").size().to_dict())

# saturation: distribution of the truth formula's raw explained fraction
raws = []
for r in b.itertuples(index=False):
    fs = r.formula_scores
    if fs.get(r.truth_formula, -9) > -0.5:
        raws.append(fs[r.truth_formula])
print("\ntruth formula adjusted score p10/p50/p90:", np.percentile(raws, [10, 50, 90]).round(3))
print("best adjusted score in window p10/p50/p90:",
      np.percentile([[max(v for v in r.formula_scores.values() if v > -0.5)] for r in b.itertuples(index=False)][0]
                    if False else [max([v for v in r.formula_scores.values() if v > -0.5], default=np.nan)
                                   for r in b.itertuples(index=False)], [10, 50, 90]).round(3))
allsc = np.array([v for r in b.itertuples(index=False) for v in r.formula_scores.values() if v > -0.5])
print("all candidate scores: >0.6", float((allsc > 0.6).mean()), ">0.7", float((allsc > 0.7).mean()),
      ">0.8", float((allsc > 0.8).mean()))
print("n candidates scored:", len(allsc))
