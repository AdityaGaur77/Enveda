import pickle
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2]
W = R / "analysis/deepseek/work"
clean = set(pd.read_parquet(W / "r5_clean150.parquet").key.astype(str))
rows = {str(r["qk"]): r for r in pickle.load(open(W / "r5_scores_300.pkl", "rb"))["rows"] if str(r["qk"]) in clean}
rows.update({str(r["qk"]): r for r in pickle.load(open(W / "r5_scores_1000.pkl", "rb"))["rows"] if str(r["qk"]) in clean})
sp = pd.read_parquet(W / "r5_spectra.parquet")
sp = sp[sp.key.astype(str).isin(clean)]
meta = []
for qk, g in sp.groupby(sp.key.astype(str)):
    r = rows.get(qk)
    if r is None:
        continue
    ads = set(g.adduct.astype(str))
    pols = set(g.pol.astype(str).str.lower())
    meta.append(dict(qk=qk, n=len(r["keys"]), all4=all(np.isfinite(np.asarray(r[m], float)).all() for m in ("v10", "v9", "cp", "v11")),
                     any4=all(np.isfinite(np.asarray(r[m], float)).any() for m in ("v10", "v9", "cp", "v11")),
                     pos_only=pols <= {"positive", "pos", "+"}, has_mh="[M+H]+" in ads,
                     neg=any(x.startswith("neg") or x == "-" for x in pols), adducts=";".join(sorted(ads)), spectra=len(g)))
d = pd.DataFrame(meta)
print("lists", len(d), "all4 finite", int(d.all4.sum()), "any4", int(d.any4.sum()))
print("pos_only", int(d.pos_only.sum()), "nonweak", int((~d.pos_only).sum()), "has_mh", int(d.has_mh.sum()))
print("nonweak+mh", int((~d.pos_only & d.has_mh).sum()), "weak+mh", int((d.pos_only & d.has_mh).sum()))
print("adducts", d.adducts.value_counts().to_dict())
print(d[~d.pos_only][["qk", "n", "all4", "has_mh", "adducts", "spectra"]].to_string(index=False))
print("non-all4 rows")
print(d[~d.all4][["qk", "n", "any4", "pos_only", "has_mh", "adducts"]].to_string(index=False))
