"""Sanity check: does the analog library/neighbour machinery find anything for r5 positive-mode lists?"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(r'C:/Users/adity/Downloads/Enveda')
W = R / 'analysis/deepseek/work'
SRC = R / 'analysis/deepseek/p524_kaggle_out/analog_src'
sys.path.insert(0, str(SRC))
import analog_core as ac

lib = __import__('pickle').loads((W / 't13_anlib.pkl').read_bytes())
sp = pd.read_parquet(W / 'r5_spectra.parquet')
sp['key'] = sp.key.astype(str)
clean = pd.read_parquet(W / 'r5_clean150.parquet')
cleankeys = set(clean.key.astype(str))
sp = sp[sp.key.isin(cleankeys)]
mode = sp.groupby('key').pol.apply(lambda s: sorted({str(x).strip().lower() for x in s}))
pos = [k for k, v in mode.items() if all(x[:1] in ('p', '+') for x in v)]
neg = [k for k, v in mode.items() if all(x[:1] in ('n', '-') for x in v)]
print('pos', len(pos), 'neg', len(neg))
for tag, keys in (('pos', pos[:6]), ('neg', neg)):
    for qk in keys:
        g = sp[sp.key == qk]
        qs = []
        for r in g.itertuples(index=False):
            m, i = ac.top_peaks(r.mzs, r.its, r.precursor_mz)
            if len(m) >= 3:
                qs.append((str(r.adduct), float(r.precursor_mz), m, i))
        dm, _ = ac.direct_match(lib, qs)
        nb = ac.neighbours(lib, qs)
        nc = 0
        if nb:
            c = ac.generate_candidates(lib, nb)
            nc = 0 if c is None else len(c)
        print(tag, qk, 'adducts', sorted(set(a for a, *_ in qs)), 'dm %.3f' % dm, 'nb', len(nb), 'cands', nc)
