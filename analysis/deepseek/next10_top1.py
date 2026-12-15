"""Delta top-1 (the board's likely metric) for the next10 survivors, paired bootstrap CI."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

NBOOT = 10000
ARMS = {
    'base k=2': dict(lam=(0.5, 0.5), koff=1),
    'base^0.5': dict(lam=(0.5, 0.5), beta=0.5),
    'lams [0.65,0.5]': dict(lam=(0.65, 0.5)),
    'base^0.75': dict(lam=(0.5, 0.5), beta=0.75),
}


def fuse_on(m, lam, beta=1.0, koff=0):
    b = [1.0 / (koff + i + 1) ** beta for i in range(len(m['smis']))]
    return gl_fuse.rerank_multi(m['smis'], None, b, m['fms'][:25],
                                [m['sc']['metfrag'], m['sc']['glacier']], list(lam), top_n=25, min_covered=2)


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    for pname, rows in (('CLEAN', [m for m in mols if not m['truth_in_msg']]),
                        ('NOT_TRAIN', [m for m in mols if not m['truth_in_msg_train']])):
        kz = [fuse_on(m, lam=(0.5, 0.5)) for m in rows]
        hz = np.array([1.0 if o[0] == m['truth'] else 0.0 for m, o in zip(rows, kz)])
        rng = np.random.default_rng(11)
        draws = rng.integers(0, len(rows), size=(NBOOT, len(rows)))
        print(f'{pname} n={len(rows)}  kz top1 {hz.mean():.4f} ({int(hz.sum())})')
        for label, kw in ARMS.items():
            h = np.array([1.0 if fuse_on(m, **kw)[0] == m['truth'] else 0.0 for m in rows])
            d = h[draws].mean(axis=1) - hz[draws].mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f'  {label:18s} top1 {h.mean():.4f} ({int(h.sum())})  d {h.mean()-hz.mean():+.4f} '
                  f'[{lo:+.4f},{hi:+.4f}]')


if __name__ == '__main__':
    main()
