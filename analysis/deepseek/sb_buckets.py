"""Bucket decomposition of the OLD bench (no neural needed): how much MRR mass sits in ranks 2-25?

The hidden board probe (budget.md) says rank1 44.0 %, ranks 2-5 8.5 %, 6-25 3.3 %, absent 38.8-44 %, i.e. MRR mass
0.440 / 0.037 / 0.004. A bench whose 2-25 mass is several times larger over-rewards every reordering change.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))


def fuse(m, lam, koff=0):
    n = len(m['smis'])
    b = [1.0 / (koff + i + 1) for i in range(n)]
    o = gl_fuse.rerank_multi(m['smis'], None, b, m['fms'], [m['sc']['metfrag'], m['sc']['glacier']],
                             list(lam), top_n=25, min_covered=2)
    return o


def buckets(rows, orders):
    r = np.array([o.index(m['truth']) + 1 if m['truth'] in o else 99 for m, o in zip(rows, orders)])
    out = {}
    for name, sel in (('rank1', r == 1), ('2-5', (r >= 2) & (r <= 5)), ('6-25', (r >= 6) & (r <= 25)),
                      ('absent', r > 25)):
        out[name] = (float(sel.mean()), float(np.mean(np.where(sel, 1.0 / np.minimum(r, 99), 0.0))))
    out['mrr'] = float(np.mean(np.where(r <= 25, 1.0 / np.minimum(r, 99), 0.0)))
    return out


for pname, rows in (('CLEAN', [m for m in mols if not m['truth_in_msg']]),
                    ('NOT_TRAIN', [m for m in mols if not m['truth_in_msg_train']])):
    print(f'{pname} n={len(rows)}')
    pop = [list(range(len(m['smis']))) for m in rows]
    kz = [fuse(m, (0.5, 0.5)) for m in rows]
    gl085 = [fuse(m, (0.5, 0.85)) for m in rows]
    for name, o in (('pop base  ', pop), ('kz 0.5/0.5', kz), ('[0.5,0.85]', gl085)):
        b = buckets(rows, o)
        print(f'  {name}: rank1 {b["rank1"][0]:.3f} (mass {b["rank1"][1]:.3f})  2-5 {b["2-5"][0]:.3f} '
              f'(mass {b["2-5"][1]:.3f})  6-25 {b["6-25"][0]:.3f} (mass {b["6-25"][1]:.3f})  '
              f'absent {b["absent"][0]:.3f}  MRR {b["mrr"]:.4f}  mass2-25 '
              f'{b["2-5"][1] + b["6-25"][1]:.4f}')
    print()
print('hidden board probes (budget.md): rank1 0.440 / 2-5 0.037 / 6-25 0.004 / absent 0.388-0.442 / MRR 0.481')
print('real pipeline SIM   (budget.md): rank1 0.543 / 2-5 0.416 / 6-25 0.035 / absent 0.006   / MRR 0.7294')
