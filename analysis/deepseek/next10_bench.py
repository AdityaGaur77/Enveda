"""NEXT10 bench measurements: fusion-cell knobs on the MSG-free bench.

Arms (all one-change off kz's fusion call):
  baseline            kz: [0.5,0.5], top_n=25, min_covered=2, base 1/(i+1)
  min_covered=1       allow a group where only one model covers >=1 member
  base exponent 0.75  _base_scores = 1/(i+1)**0.75  (flatter prior -> models bite harder)
  base exponent 1.25  sharper prior -> models bite less
  NLC W 1.5 / 2.0     the queued NLC insertion with a higher weight (stacked variant)

Writes analysis/deepseek/work/next10/bench.json + prints paired tables on CLEAN (394) and NOT_TRAIN (541).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/next10'
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

CELL = (ROOT / 'analysis/deepseek/nlc_patch_new.txt').read_text(encoding='utf-8')
NS: dict = {}
exec(compile(CELL[:CELL.index('def _nlc_apply')], 'nlc_cell', 'exec'), NS)
NS['NLC_RANK1'] = False

NBOOT = 10000


def fuse_on(m, order, lam, mc=2, beta=1.0):
    n = len(order)
    smis2 = [m['smis'][i] for i in order]
    fms2 = [m['fms'][i] for i in order]
    b = [1.0 / (i + 1) ** beta for i in range(n)]
    cols = [m['sc']['metfrag'], m['sc']['glacier']]
    o2 = gl_fuse.rerank_multi(smis2, None, b, fms2, cols, list(lam), top_n=n, min_covered=mc)
    return [order[i] for i in o2]


def nlc_w(m, order, rec, w):
    if rec['score'] is None:
        return list(order)
    NS['NLC_W'] = w
    L = [m['smis'][i] for i in order]
    sc = np.asarray([rec['score'][i] for i in order], dtype=float)
    M, _ = NS['nlc_rerank'](L, sc, rec['strength'], False)
    pos = {}
    for i, s in enumerate(L):
        pos.setdefault(s, []).append(i)
    new = [pos[s].pop(0) for s in M]
    return [order[i] for i in new]


def rrs(mols, orders):
    out = np.zeros(len(mols))
    for k, (m, o) in enumerate(zip(mols, orders)):
        t = m['truth']
        if t < len(o):
            out[k] = 1.0 / (o.index(t) + 1)
    return out


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    scores = json.loads((OUT.parent / 'stack/nlc_scores.json').read_text(encoding='utf-8'))
    for m in mols:
        m['nlc'] = scores.get(m['mid'], dict(score=None, strength=0.0))
    POP = {'CLEAN': [m for m in mols if not m['truth_in_msg']],
           'NOT_TRAIN': [m for m in mols if not m['truth_in_msg_train']]}

    res = {}
    for pname, rows in POP.items():
        ids = [list(range(len(m['smis']))) for m in rows]
        print('=' * 118)
        print(f'{pname}  n={len(rows)}')
        print('=' * 118)
        kz = [fuse_on(m, o, (0.5, 0.5)) for m, o in zip(rows, ids)]
        rr_kz = rrs(rows, kz)
        kz_mrr, kz_r1 = rr_kz.mean(), sum(1 for m, o in zip(rows, kz) if o[0] == m['truth'])
        rng = np.random.default_rng(11)
        draws = rng.integers(0, len(rows), size=(NBOOT, len(rows)))

        def arm(label, orders):
            rr = rrs(rows, orders)
            d = rr[draws].mean(axis=1) - rr_kz[draws].mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            fix = sum(1 for m, o, k in zip(rows, orders, kz) if o[0] == m['truth'] and not (k[0] == m['truth']))
            brk = sum(1 for m, o, k in zip(rows, orders, kz) if not (o[0] == m['truth']) and k[0] == m['truth'])
            r1 = sum(1 for m, o in zip(rows, orders) if o[0] == m['truth'])
            print(f'  {label:36s} MRR {rr.mean():.4f}  dMRR {rr.mean()-kz_mrr:+.4f} '
                  f'[{lo:+.4f},{hi:+.4f}]  r1 {r1:3d}  +{fix}/-{brk}')
            res[f'{pname}|{label}'] = dict(mrr=float(rr.mean()), dmrr=float(rr.mean() - kz_mrr),
                                           ci=[float(lo), float(hi)], r1=int(r1), fixed=int(fix), broken=int(brk))

        print(f'  {"baseline kz":36s} MRR {kz_mrr:.4f}  dMRR +0.0000  r1 {kz_r1:3d}')
        arm('min_covered=1 @kz', [fuse_on(m, o, (0.5, 0.5), mc=1) for m, o in zip(rows, ids)])
        arm('min_covered=1 @[0.5,0.85]', [fuse_on(m, o, (0.5, 0.85), mc=1) for m, o in zip(rows, ids)])
        arm('base^0.75 @kz', [fuse_on(m, o, (0.5, 0.5), beta=0.75) for m, o in zip(rows, ids)])
        arm('base^1.25 @kz', [fuse_on(m, o, (0.5, 0.5), beta=1.25) for m, o in zip(rows, ids)])
        arm('base^0.75 @[0.5,0.85]', [fuse_on(m, o, (0.5, 0.85), beta=0.75) for m, o in zip(rows, ids)])
        arm('NLC W=1.0 -> kz', [fuse_on(m, nlc_w(m, o, m['nlc'], 1.0), (0.5, 0.5)) for m, o in zip(rows, ids)])
        arm('NLC W=1.5 -> kz', [fuse_on(m, nlc_w(m, o, m['nlc'], 1.5), (0.5, 0.5)) for m, o in zip(rows, ids)])
        arm('NLC W=2.0 -> kz', [fuse_on(m, nlc_w(m, o, m['nlc'], 2.0), (0.5, 0.5)) for m, o in zip(rows, ids)])
        arm('NLC W=1.5 -> [0.5,0.85]', [fuse_on(m, nlc_w(m, o, m['nlc'], 1.5), (0.5, 0.85)) for m, o in zip(rows, ids)])
        arm('NLC W=2.0 -> [0.5,0.85]', [fuse_on(m, nlc_w(m, o, m['nlc'], 2.0), (0.5, 0.85)) for m, o in zip(rows, ids)])

    (OUT / 'bench.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('\nwrote', OUT / 'bench.json')


if __name__ == '__main__':
    main()
