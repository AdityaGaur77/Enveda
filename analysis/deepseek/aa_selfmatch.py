"""Check 4: does the existing library channel already find the bench truth?

For each big_depth truth, compare its query spectra with the spectra of its OWN key in
work/siteloc/lib.npz (the library the deployed engine searches). If the truth's own
compound is already a library hit (modcos >= 0.6, >= 6 matches), the existing engine-1 /
N-1c library channel already puts it in the main list, and the analogue tier overlay adds
nothing for that molecule.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import analog_neighbors as an

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
TAU, MINM = 0.6, 6

L = np.load(an.LIB)
lk, la, lp, off, lmz, lw = L["key"], L["adduct"], L["prec"], L["off"], L["mz"], L["w"]
K = pd.read_parquet(an.KEYS)
kstr = K.key.astype(str).values
kidx = {k: i for i, k in enumerate(kstr)}
print("library spectra", len(lk), "keys", len(kstr), flush=True)

pop = pd.read_parquet(W / "big_depth_population.parquet")
sp = pd.read_parquet(W / "big_depth_tims_spectra.parquet")
by = {}
for r in sp.itertuples(index=False):
    by.setdefault(str(r.inchikey14), []).append(dict(
        mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
        precursor_mz=float(r.precursor_mz), adduct=str(r.adduct)))

rows = []
for r in pop.itertuples(index=False):
    key = str(r.key)
    g = by.get(key, [])
    if not g:
        rows.append(dict(key=key, found=False))
        continue
    adc = pd.Series([x["adduct"] for x in g]).value_counts()
    ad = "[M+H]+" if "[M+H]+" in adc.index else ("[M-H]-" if "[M-H]-" in adc.index else adc.index[0])
    qs = sorted([x for x in g if x["adduct"] == ad], key=lambda x: -len(x["mzs"]))[:3]
    q = []
    for x in qs:
        mz, w = an.prep(x["mzs"], x["intensities"], x["precursor_mz"])
        if len(mz) >= 3:
            q.append((mz, w, x["precursor_mz"]))
    tk = kidx.get(key, -1)
    if tk < 0:
        rows.append(dict(key=key, found=False, why="key not in lib"))
        continue
    self_idx = np.flatnonzero(lk == tk)
    best = 0.0
    best_n = 0
    best_ad = ""
    for (mzq, wq, pq) in q:
        for j in self_idx:
            sc, nm = an.modcos(mzq, wq, pq, lmz[off[j]:off[j + 1]], lw[off[j]:off[j + 1]], lp[j], an.TOL)
            if sc > best:
                best, best_n, best_ad = float(sc), int(nm), str(an.ADDUCTS[int(la[j])]) if int(la[j]) < len(an.ADDUCTS) else ""
    rows.append(dict(key=key, found=True, self_modcos=best, self_nmatch=best_n, self_adduct=best_ad,
                     n_query_spec=len(q), n_self_libspec=len(self_idx)))
    print(key, round(best, 3), best_n, best_ad, flush=True)

d = pd.DataFrame(rows)
print("\nn", len(d), "with query spectra", int(d.found.sum()) if "found" in d else 0)
print(d[["self_modcos", "self_nmatch"]].describe().to_string())
hit = d[(d.self_modcos >= TAU) & (d.self_nmatch >= MINM)]
print("\nown-key library hit (modcos>=%.2f, matches>=%d): %d / %d = %.2f"
      % (TAU, MINM, len(hit), len(d), len(hit) / len(d)))
print("modcos >= 0.8:", int((d.self_modcos >= 0.8).sum()), ">= 0.9:", int((d.self_modcos >= 0.9).sum()),
      "== 1.0:", int((d.self_modcos >= 0.999).sum()))
d.to_parquet(W / "aa_selfmatch.parquet", index=False)
