import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import analog_neighbors as an

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
L = np.load(an.LIB)
lk, lp, off, lmz, lw = L["key"], L["prec"], L["off"], L["mz"], L["w"]
K = pd.read_parquet(an.KEYS)
kstr = K.key.astype(str).values
print("n spec", len(lk), "n keys", len(kstr), "NB", an.NB, "PRE", an.PRE)
LF, LN = an.build_features_arrays(off, lmz, lw, lp, len(lk))
LFt, LNt = LF.T.tocsr(), LN.T.tocsr()
print("LF", LF.shape, "LFt", LFt.shape, "LN", LN.shape, "LNt", LNt.shape)

te = pd.read_parquet(ROOT / "data/test.parquet")
mid = sorted(te.molecule_id.astype(str).unique())[0]
g = te[te.molecule_id.astype(str) == mid]
adc = g.adduct.value_counts()
ad = "[M+H]+" if "[M+H]+" in adc.index else ("[M-H]-" if "[M-H]-" in adc.index else adc.index[0])
qs = sorted([r for r in g.itertuples(index=False) if r.adduct == ad], key=lambda r: -len(np.asarray(r.ms2_mzs)))[:3]
q = []
for r in qs:
    mz, w = an.prep(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
    if len(mz) >= 3:
        q.append((mz, w, float(r.precursor_mz)))
print("n q", len(q))
QF, QN = an.build_features_lists([z[0] for z in q], [z[1] for z in q], [z[2] for z in q])
print("QF", QF.shape, "QN", QN.shape)
A = QF @ LFt
B = QN @ LNt
print("A", A.shape, "B", B.shape)
Sc = A.toarray() + B.toarray()
print("Sc", Sc.shape, "dtype", Sc.dtype)
s = Sc[0]
print("s", s.shape, "max index argpart", int(np.argpartition(-s, an.PRE)[0]))
top = np.argpartition(-s, an.PRE)[:an.PRE]
print("top", top.shape, "max", int(top.max()), "s size", s.size)
print("mask", (s[top] > 0).sum())
