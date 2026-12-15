"""NEXT10 round 3: shape of the rank prior and the ICE-weight curve, one change each, off kz."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/next10'
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

NBOOT = 10000


def fuse_on(m, order, lam, beta=1.0, koff=0, top_n=25, tie_eps=1e-9):
    n = len(order)
    smis2 = [m['smis'][i] for i in order]
    fms2 = [m['fms'][i] for i in order]
    b = [1.0 / (koff + i + 1) ** beta for i in range(n)]
    o2 = gl_fuse.rerank_multi(smis2, None, b, fms2, [m['sc']['metfrag'], m['sc']['glacier']],
                              list(lam), top_n=top_n, min_covered=2, tie_eps=tie_eps)
    return [order[i] for i in o2]


def rrs(mols, orders):
    out = np.zeros(len(mols))
    for k, (m, o) in enumerate(zip(mols, orders)):
        t = m['truth']
        if t < len(o):
            out[k] = 1.0 / (o.index(t) + 1)
    return out


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    POP = {'CLEAN': [m for m in mols if not m['truth_in_msg']],
           'NOT_TRAIN': [m for m in mols if not m['truth_in_msg_train']]}
    res = {}
    for pname, rows in POP.items():
        ids = [list(range(len(m['smis']))) for m in rows]
        print('=' * 122)
        print(f'{pname}  n={len(rows)}')
        print('=' * 122)
        kz = [fuse_on(m, o, (0.5, 0.5)) for m, o in zip(rows, ids)]
        rr_kz = rrs(rows, kz)
        kz_mrr = rr_kz.mean()
        rng = np.random.default_rng(11)
        draws = rng.integers(0, len(rows), size=(NBOOT, len(rows)))
        base_d = rr_kz[draws].mean(axis=1)

        def arm(label, orders):
            rr = rrs(rows, orders)
            d = rr[draws].mean(axis=1) - base_d
            lo, hi = np.percentile(d, [2.5, 97.5])
            fix = sum(1 for m, o, k in zip(rows, orders, kz) if o[0] == m['truth'] and not (k[0] == m['truth']))
            brk = sum(1 for m, o, k in zip(rows, orders, kz) if not (o[0] == m['truth']) and k[0] == m['truth'])
            r1 = sum(1 for m, o in zip(rows, orders) if o[0] == m['truth'])
            print(f'  {label:30s} MRR {rr.mean():.4f}  dMRR {rr.mean()-kz_mrr:+.4f} '
                  f'[{lo:+.4f},{hi:+.4f}]  r1 {r1:3d}  +{fix}/-{brk}')
            res[f'{pname}|{label}'] = dict(mrr=float(rr.mean()), dmrr=float(rr.mean() - kz_mrr),
                                           ci=[float(lo), float(hi)], r1=int(r1), fixed=int(fix), broken=int(brk))

        print(f'  {"baseline kz":30s} MRR {kz_mrr:.4f}  dMRR +0.0000  r1 '
              f'{sum(1 for m, o in zip(rows, kz) if o[0] == m["truth"]):3d}')

        def A(label, **kw):
            lam = kw.pop('lam', (0.5, 0.5))
            arm(label, [fuse_on(m, o, lam, **kw) for m, o in zip(rows, ids)])

        A('base^0.5', beta=0.5)
        A('base k=2', koff=1)
        A('base k=5', koff=4)
        A('top_n=10', top_n=10)
        A('tie_eps=0', tie_eps=0.0)
        A('lams [0.55,0.5]', lam=(0.55, 0.5))
        A('lams [0.60,0.5]', lam=(0.60, 0.5))
        A('lams [0.70,0.5]', lam=(0.70, 0.5))
        A('lams [0.80,0.5]', lam=(0.80, 0.5))

    (OUT / 'bench_r3.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('\nwrote', OUT / 'bench_r3.json')


if __name__ == '__main__':
    main()
