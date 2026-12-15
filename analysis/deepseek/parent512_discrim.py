"""Offline, MSG-free separation check for the PS evidence score (optimistic, same-structure bound).

For sampled competition-train structures with >= 2 [M+H]+ spectra: build a one-spectrum "query" consensus from the
last spectrum and a "parent library" consensus from the rest, then compare the PS modified cosine to that parent's
own library spectrum versus a random other structure's library spectrum (same adduct).

This is the *upper bound* for PS: PS itself compares a one-step derivative's query to its parent's spectrum with the
precursor shift allowed, which is strictly harder. No MassSpecGym rows are read; only data/train.parquet.

Run: py -3.14 -X utf8 analysis/deepseek/parent512_discrim.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
VC = ROOT / "analysis/deepseek/work/parent512/e365_vt_core.py"
OUT = ROOT / "analysis/deepseek/work/parent512/parent512_discrim.txt"
RNG = np.random.default_rng(7)

spec = importlib.util.spec_from_file_location("vt_core_ps", VC)
vc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vc)

tr = pd.read_parquet(ROOT / "data/train.parquet",
                     columns=["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
tr = tr[tr.adduct == "[M+H]+"]

groups = []
for ik, g in tr.groupby("inchikey14", sort=False):
    if len(g) >= 2:
        groups.append((ik, g))
print("keys with >=2 [M+H]+ spectra:", len(groups))
RNG.shuffle(groups)
groups = groups[:1500]

lib_single = {}
for ik, g in groups:
    rows = [(float(p), np.asarray(m, np.float64), np.asarray(i, np.float64))
            for p, m, i in zip(g.precursor_mz.values, g.ms2_mzs.values, g.ms2_normalized_intensities.values)]
    c = vc.ps_consensus(rows)
    if c is not None:
        lib_single[ik] = c
keys = [k for k, _ in groups if k in lib_single]
print("keys with a usable consensus:", len(keys))

true_scores, rand_scores, true_peaks = [], [], []
minm = 4
for i, ik in enumerate(keys):
    g = dict(groups)[ik]
    rows = [(float(p), np.asarray(m, np.float64), np.asarray(i2, np.float64))
            for p, m, i2 in zip(g.precursor_mz.values, g.ms2_mzs.values, g.ms2_normalized_intensities.values)]
    q = vc.ps_consensus(rows[-1:])                  # one spectrum as the query
    if q is None:
        continue
    sc, n = vc.ps_modcos(q, lib_single[ik])
    true_scores.append(sc); true_peaks.append(n)
    jk = keys[int(RNG.integers(0, len(keys)))]
    if jk == ik:
        continue
    sc2, _ = vc.ps_modcos(q, lib_single[jk])
    rand_scores.append(sc2)

t = np.array(true_scores); r = np.array(rand_scores); pk = np.array(true_peaks)
# the runner discards rows with fewer than `minm` matched peaks: score becomes 0
t_gated = np.where(pk >= minm, t, 0.0)
lines = [
    f"sampled keys: {len(keys)}; queries with a consensus: {len(t)}",
    f"true parent:  median {np.median(t):.3f}  mean {t.mean():.3f}  >=0.5: {np.mean(t >= 0.5):.2%}  "
    f">=0.8: {np.mean(t >= 0.8):.2%}",
    f"random parent: median {np.median(r):.3f}  mean {r.mean():.3f}  >=0.5: {np.mean(r >= 0.5):.2%}",
    f"matched peaks (true): median {np.median(pk):.0f}  >=4: {np.mean(pk >= 4):.2%}",
    f"after the minm={minm} gate, true score: median {np.median(t_gated):.3f}  mean {t_gated.mean():.3f}",
    f"AUC(true > random): {np.mean(t[:, None] > r[None, :]):.3f}",
]
txt = "\n".join(lines)
OUT.write_text(txt + "\n", encoding="utf-8")
print(txt)
