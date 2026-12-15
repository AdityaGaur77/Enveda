"""How much do the surviving arms overlap? Per-molecule dMRR correlation + rank-1 flip Jaccard."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

ARMS = {
    'kz': dict(lam=(0.5, 0.5)),
    'lam_0.85': dict(lam=(0.5, 0.85)),
    'lam_1.0': dict(lam=(0.5, 1.0)),
    'lam_ice_0.65': dict(lam=(0.65, 0.5)),
    'base^0.5': dict(lam=(0.5, 0.5), beta=0.5),
    'base k=2': dict(lam=(0.5, 0.5), koff=1),
    'base^0.75': dict(lam=(0.5, 0.5), beta=0.75),
}


def fuse_on(m, lam, beta=1.0, koff=0):
    n = len(m['smis'])
    b = [1.0 / (koff + i + 1) ** beta for i in range(n)]
    o2 = gl_fuse.rerank_multi(m['smis'], None, b, m['fms'][:25],
                              [m['sc']['metfrag'], m['sc']['glacier']], list(lam), top_n=25, min_covered=2)
    return o2


def mrr_of(m, o):
    t = m['truth']
    return 1.0 / (o.index(t) + 1) if t < len(o) else 0.0


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    for pname, rows in (('CLEAN', [m for m in mols if not m['truth_in_msg']]),
                        ('NOT_TRAIN', [m for m in mols if not m['truth_in_msg_train']])):
        orders = {k: [fuse_on(m, **kw) for m in rows] for k, kw in ARMS.items()}
        base = np.array([mrr_of(m, o) for m, o in zip(rows, orders['kz'])])
        D, F = {}, {}
        for k in ARMS:
            if k == 'kz':
                continue
            rr = np.array([mrr_of(m, o) for m, o in zip(rows, orders[k])])
            D[k] = rr - base
            F[k] = frozenset(i for i, (m, o) in enumerate(zip(rows, orders[k]))
                             if o[0] == m['truth'] and not (orders['kz'][i][0] == m['truth']))
        ks = list(D)
        print('=' * 110)
        print(f'{pname} n={len(rows)}   per-molecule dMRR correlation (Pearson)')
        print('            ' + ''.join(f'{k:>14s}' for k in ks))
        for a in ks:
            print(f'  {a:12s}' + ''.join(f'{np.corrcoef(D[a], D[b])[0, 1]:14.2f}' for b in ks))
        print('  rank-1 flip sets (size / Jaccard vs next):')
        for a in ks:
            row = []
            for b in ks:
                u = len(F[a] | F[b])
                row.append((len(F[a] & F[b]) / u) if u else 0.0)
            print(f'  {a:12s} n_flip={len(F[a]):3d}  ' + ' '.join(f'{v:.2f}' for v in row))
        print('  fired (order differs from kz):',
              {k: sum(1 for m, o, b2 in zip(rows, orders[k], orders['kz']) if o != b2) for k in ARMS})


if __name__ == '__main__':
    main()
