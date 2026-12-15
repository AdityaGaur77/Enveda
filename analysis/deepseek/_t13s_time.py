"""T13_SUBF bench: time frag coverage and inspect spectra shape."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/formula_eval"))
import frag_rescore as frag  # noqa: E402

sp = pd.read_parquet(W / "r5_spectra.parquet")
print("spectra rows", len(sp), "mols", sp.key.nunique())
print("per mol q", np.quantile(sp.groupby("key").size(), [.1, .5, .9, 1]))
print("adducts", sp.adduct.value_counts().head(8).to_dict())
print("peak counts", np.quantile(sp.mzs.map(len), [.1, .5, .9, 1]))

g = sp[sp.key == sp.key.iloc[0]]
spec = []
for r in g.itertuples(index=False):
    mz = np.asarray(r.mzs, float)
    it = np.asarray(r.its, float)
    k = min(len(mz), len(it))
    spec.append(dict(mz=mz[:k], it=it[:k], adduct=str(r.adduct), prec=float(r.precursor_mz),
                     mode=1 if str(r.pol).lower().startswith("pos") else -1))
frag.warmup()
t0 = time.time()
cache = {}
out = frag.score_molecule(spec, ["CCOC(=O)c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O"] * 12, cfg=None, cache=cache)
print("24 cand scores", np.round(out, 3)[:6], "sec", round(time.time() - t0, 2))
t0 = time.time()
out = frag.score_molecule(spec, ["CCOC(=O)c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O"] * 12, cfg=None, cache=cache)
print("cached sec", round(time.time() - t0, 3))

# a heavy realistic candidate set from the bench
cands = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "smiles"])
sm = cands.smiles.astype(str).drop_duplicates().head(30).tolist()
t0 = time.time()
out = frag.score_molecule(spec, sm, cfg=None, cache={})
print("30 fresh cands sec", round(time.time() - t0, 2), "parsed", sum(v is not None for v in out))
