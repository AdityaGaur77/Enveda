"""Fill the family gap: base = 1/(i+3), one change off kz."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

NBOOT = 10000


def fuse_on(m, order, koff):
    n = len(order)
    b = [1.0 / (koff + i + 1) for i in range(n)]
    o2 = gl_fuse.rerank_multi([m['smis'][i] for i in order], None, b, [m['fms'][i] for i in order],
                              [m['sc']['metfrag'], m['sc']['glacier']], [0.5, 0.5], top_n=25, min_covered=2)
    return [order[i] for i in o2]


def rrs(mols, orders):
    out = np.zeros(len(mols))
    for k, (m, o) in enumerate(zip(mols, orders)):
        t = m['truth']
        if t < len(o):
            out[k] = 1.0 / (o.index(t) + 1)
    return out


mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
for pname, rows in (('CLEAN', [m for m in mols if not m['truth_in_msg']]),
                    ('NOT_TRAIN', [m for m in mols if not m['truth_in_msg_train']])):
    ids = [list(range(len(m['smis']))) for m in rows]
    kz = [fuse_on(m, o, 0) for m, o in zip(rows, ids)]
    rr_kz = rrs(rows, kz)
    rng = np.random.default_rng(11)
    draws = rng.integers(0, len(rows), size=(NBOOT, len(rows)))
    base_d = rr_kz[draws].mean(axis=1)
    print(f'{pname} n={len(rows)}  kz {rr_kz.mean():.4f} r1 {sum(1 for m,o in zip(rows,kz) if o[0]==m["truth"])}')
    for koff, label in ((2, '1/(i+3)'),):
        orders = [fuse_on(m, o, koff) for m, o in zip(rows, ids)]
        rr = rrs(rows, orders)
        d = rr[draws].mean(axis=1) - base_d
        lo, hi = np.percentile(d, [2.5, 97.5])
        fix = sum(1 for m, o, k in zip(rows, orders, kz) if o[0] == m['truth'] and not (k[0] == m['truth']))
        brk = sum(1 for m, o, k in zip(rows, orders, kz) if not (o[0] == m['truth']) and k[0] == m['truth'])
        r1 = sum(1 for m, o in zip(rows, orders) if o[0] == m['truth'])
        print(f'  {label:12s} MRR {rr.mean():.4f} d {rr.mean()-rr_kz.mean():+.4f} [{lo:+.4f},{hi:+.4f}] '
              f'r1 {r1} +{fix}/-{brk}')
