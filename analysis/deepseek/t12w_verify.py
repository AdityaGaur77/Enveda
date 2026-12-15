"""Verify the T12_WEIGHTS fusion emulation against the real gl_fuse.rerank_multi."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path('ext/ahmedberatozer__casmi26-glacier').resolve()))
import gl_fuse
import t12w_lib as L

D = L.load()
bad = 0
checked = 0
for d in D:
    rec = L.prep(d, d['san'])
    if not any(g['tpos'] is not None for g in rec['gs']):
        continue
    L25 = rec['smi']
    fms = [d['formula'][d['smi'].index(s)] for s in L25]
    sdicts = [{s: float(v) for s, v in zip(L25, d['S'][m][rec['o']])} for m in L.MODELS]
    rest = L25[1:]
    base = [1.0 / (i + 2) for i in range(len(rest))]
    tsmi = L25[rec['keys'].index(d['tkey'])]
    for lam in (L.SHIP_A, np.array([.4, .4, 1.2, 0.]), np.array([.5, 0., 1.2, .3])):
        o = gl_fuse.rerank_multi(rest, None, base, fms[1:], sdicts, list(lam), top_n=len(rest), min_covered=2)
        real = [L25[0]] + [rest[i] for i in o]
        rr_real = real.index(tsmi) + 1
        _, tr = L.mrr_one(rec, lam)
        checked += 1
        if rr_real != tr:
            bad += 1
            if bad <= 6:
                print('MISMATCH', d['qk'], lam, 'real', rr_real, 'mine', tr, 'dt', rec['tr0'],
                      [(list(map(int, g['slots'])), g['tpos']) for g in rec['gs']])
print('checked', checked, 'mismatch', bad)
