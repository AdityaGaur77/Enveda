"""Deployment check: does the *test* set have close library analogues like the big_depth bench did?

For 80 random public-test molecules: main-adduct spectra -> the same prefilter + exact modified
cosine as analog_neighbors.py, NO key exclusion (there is no truth to exclude). Report
  * top-1 modified cosine (bench: median 0.923, p10 0.806, 79/100 >= 0.85)
  * number of distinct library keys at >= 0.85 / >= 0.90
  * mean pairwise Tanimoto among those keys (near 1.0 => all the same compound; ~0.5 => analogues)
The bench's neighbour lists were per-key and group-excluded, so its top-1 is always a *different*
compound; a test query whose own compound is in the library will show a cluster of near-duplicate
structures at cosine >= 0.9, which is what the pairwise Tanimoto separates.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import analog_neighbors as an

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

N = 80
rng = np.random.default_rng(3)

L = np.load(an.LIB)
lk, lp, off, lmz, lw = L["key"], L["prec"], L["off"], L["mz"], L["w"]
K = pd.read_parquet(an.KEYS)
kstr, ksmi = K.key.astype(str).values, K.smiles.values
print("library spectra", len(lk), "keys", len(kstr), flush=True)
LF, LN = an.build_features_arrays(off, lmz, lw, lp, len(lk))
LFt, LNt = LF.T.tocsr(), LN.T.tocsr()
print("features", LF.nnz, LN.nnz, flush=True)

te = pd.read_parquet(ROOT / "data/test.parquet")
mids = sorted(te.molecule_id.astype(str).unique())
mids = [mids[i] for i in rng.choice(len(mids), min(N, len(mids)), replace=False)]


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return gen.GetFingerprintAsNumPy(m).astype(bool)


rows = []
for i, mid in enumerate(mids):
    g = te[te.molecule_id.astype(str) == mid]
    adc = g.adduct.value_counts()
    ad = "[M+H]+" if "[M+H]+" in adc.index else ("[M-H]-" if "[M-H]-" in adc.index else adc.index[0])
    qs = sorted([r for r in g.itertuples(index=False) if r.adduct == ad],
                key=lambda r: -len(np.asarray(r.ms2_mzs)))[:3]
    q = []
    for r in qs:
        mz, w = an.prep(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(mz) >= 3:
            q.append((mz, w, float(r.precursor_mz)))
    if not q:
        continue
    QF, QN = an.build_features_lists([z[0] for z in q], [z[1] for z in q], [z[2] for z in q])
    Sc = (QF @ LFt).toarray() + (QN @ LNt).toarray()
    best = {}
    for qi in range(len(q)):
        s = Sc[qi]
        top = np.argpartition(-s, an.PRE)[:an.PRE]
        top = top[s[top] > 0]
        mzq, wq, pq = q[qi]
        for j in top:
            j = int(j)
            sc, nm = an.modcos(mzq, wq, pq, lmz[off[j]:off[j + 1]], lw[off[j]:off[j + 1]], lp[j], an.TOL)
            kid = int(lk[j])
            if kid not in best or sc > best[kid]:
                best[kid] = float(sc)
    order = sorted(best, key=lambda k: (-best[k], k))[:120]
    hi = [k for k in order if best[k] >= 0.85][:8]
    pair = []
    fps = [(k, fp(ksmi[k])) for k in hi]
    fps = [(k, f) for k, f in fps if f is not None]
    for a in range(len(fps)):
        for b in range(a + 1, len(fps)):
            inter = np.logical_and(fps[a][1], fps[b][1]).sum()
            union = np.logical_or(fps[a][1], fps[b][1]).sum()
            pair.append(inter / union if union else 0.0)
    rows.append(dict(mid=mid, top1=best[order[0]], n85=int(sum(best[k] >= 0.85 for k in order)),
                     n90=int(sum(best[k] >= 0.90 for k in order)),
                     pair_mean=float(np.mean(pair)) if pair else np.nan, pair_max=float(np.max(pair)) if pair else np.nan))
    if (i + 1) % 10 == 0:
        print(i + 1, "/", len(mids), flush=True)

d = pd.DataFrame(rows)
print("\nn", len(d))
print("top-1 modcos quantiles:", d.top1.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
print("share top-1 >= 0.85:", round(float((d.top1 >= 0.85).mean()), 3),
      "| >= 0.90:", round(float((d.top1 >= 0.90).mean()), 3))
print("distinct keys at >=0.85:", d.n85.describe()[["min", "50%", "max"]].to_dict())
print("distinct keys at >=0.90:", d.n90.describe()[["min", "50%", "max"]].to_dict())
print("pairwise Tanimoto among >=0.85 keys: mean of per-query means",
      round(float(d.pair_mean.mean()), 3), "| queries with pair_max > 0.95:", int((d.pair_max > 0.95).sum()))
print(d.round(3).to_string(index=False))
d.to_parquet(WORK / "analog_testq.parquet", index=False)
