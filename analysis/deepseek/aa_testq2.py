"""Check 2b: fair test-set analogue density.

analog_testq.py did NOT exclude the query's own compound, so its top-1 modified cosine is
1.0 for every query (the query's own library entry). That is not comparable with the bench,
whose top-1 is always a *different* compound.

Here: identify the self key as the top-1 (cosine ~1.0), drop it and any key with Tanimoto
>= 0.95 to it, then report the best *distinct* analogue cosine and the count/pairwise
Tanimoto of distinct analogues. Also report the self key's ingest_lib.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import analog_neighbors as an

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
N = 80
rng = np.random.default_rng(3)

L = np.load(an.LIB)
lk, lp, off, lmz, lw = L["key"], L["prec"], L["off"], L["mz"], L["w"]
K = pd.read_parquet(an.KEYS)
kstr, ksmi = K.key.astype(str).values, K.smiles.values
LF, LN = an.build_features_arrays(off, lmz, lw, lp, len(lk))
LFt, LNt = LF.T.tocsr(), LN.T.tocsr()
print("library spectra", len(lk), "keys", len(kstr), flush=True)

tr = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14"]).to_pandas()
src = tr.drop_duplicates("inchikey14").set_index("inchikey14").ingest_lib


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return gen.GetFingerprintAsNumPy(m).astype(bool)


def tani(a, b):
    if a is None or b is None:
        return 0.0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


te = pd.read_parquet(ROOT / "data/test.parquet")
mids = sorted(te.molecule_id.astype(str).unique())
mids = [mids[i] for i in rng.choice(len(mids), min(N, len(mids)), replace=False)]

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
        s = np.asarray(Sc[qi]).ravel()
        if s.size != len(lk):
            print("BAD", mid, qi, Sc.shape, s.size, flush=True)
            continue
        idx = np.argsort(-s)[:an.PRE]
        idx = idx[s[idx] > 0]
        mzq, wq, pq = q[qi]
        for j in idx:
            j = int(j)
            sc, nm = an.modcos(mzq, wq, pq, lmz[off[j]:off[j + 1]], lw[off[j]:off[j + 1]], lp[j], an.TOL)
            kid = int(lk[j])
            if kid not in best or sc > best[kid]:
                best[kid] = float(sc)
    order = sorted(best, key=lambda k: (-best[k], k))
    self_key = order[0]
    self_smi = ksmi[self_key]
    self_fp = fp(self_smi)
    distinct = [k for k in order if tani(fp(ksmi[k]), self_fp) < 0.95]
    distinct = distinct[:60]
    top_dist = best[distinct[0]] if distinct else np.nan
    n85 = int(sum(best[k] >= 0.85 for k in distinct))
    n90 = int(sum(best[k] >= 0.90 for k in distinct))
    hi = [k for k in distinct if best[k] >= 0.85][:8]
    fps = [fp(ksmi[k]) for k in hi]
    pair = [tani(fps[a], fps[b]) for a in range(len(fps)) for b in range(a + 1, len(fps))]
    rows.append(dict(mid=mid, self_top1=best[self_key], self_src=src.get(str(kstr[self_key]), ""),
                     top_distinct=top_dist, n85_distinct=n85, n90_distinct=n90,
                     pair_mean=float(np.mean(pair)) if pair else np.nan,
                     pair_max=float(np.max(pair)) if pair else np.nan))
    if (i + 1) % 10 == 0:
        print(i + 1, "/", len(mids), flush=True)

d = pd.DataFrame(rows)
print("\nn", len(d))
print("self top-1 quantiles:", d.self_top1.quantile([.1, .5, .9]).round(3).to_dict())
print("self key source:")
print(d.self_src.value_counts(dropna=False).to_string())
print("top-1 DISTINCT analogue quantiles:", d.top_distinct.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
print("share distinct top-1 >= 0.85:", round(float((d.top_distinct >= 0.85).mean()), 3),
      "| >= 0.90:", round(float((d.top_distinct >= 0.90).mean()), 3))
print("distinct keys at >=0.85:", d.n85_distinct.describe()[["min", "50%", "max"]].to_dict())
print("distinct keys at >=0.90:", d.n90_distinct.describe()[["min", "50%", "max"]].to_dict())
print("pairwise Tanimoto among distinct >=0.85 keys: mean of per-query means",
      round(float(d.pair_mean.mean()), 3), "| queries with pair_max > 0.95:", int((d.pair_max > 0.95).sum()))
print(d.round(3).to_string(index=False))
d.to_parquet(W / "aa_testq2.parquet", index=False)
