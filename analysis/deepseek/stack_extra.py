"""STACK extras: where the stack gain comes from, and whether the two lambda stacks differ.

1. Clean molecules split by "NLC reordered something" (on the popularity order) / not.
2. Paired difference between the [0.5,0.85] and [0.5,1.0] stacks (both orders).
3. Rank-1 detail: who fixes/breaks vs kz.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/stack'
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

CELL = (ROOT / 'analysis/deepseek/nlc_patch_new.txt').read_text(encoding='utf-8')
NS: dict = {}
exec(compile(CELL[:CELL.index('def _nlc_apply')], 'nlc_cell', 'exec'), NS)
NS['NLC_RANK1'] = False
NS['NLC_W'] = 1.0


def fuse_on(m, order, lam):
    n = len(order)
    smis2 = [m['smis'][i] for i in order]
    fms2 = [m['fms'][i] for i in order]
    b = [1.0 / (i + 1) for i in range(n)]
    cols = [m['sc']['metfrag'], m['sc']['glacier']]
    o2 = gl_fuse.rerank_multi(smis2, None, b, fms2, cols, list(lam), top_n=n, min_covered=2)
    return [order[i] for i in o2]


def nlc_on(m, order, rec):
    if rec['score'] is None:
        return list(order), False
    L = [m['smis'][i] for i in order]
    sc = np.asarray([rec['score'][i] for i in order], dtype=float)
    M, _ = NS['nlc_rerank'](L, sc, rec['strength'], False)
    pos = {}
    for i, s in enumerate(L):
        pos.setdefault(s, []).append(i)
    new = []
    for s in M:
        new.append(pos[s].pop(0))
    return [order[i] for i in new], new != list(range(len(new)))


def rrs(mols, orders):
    out = np.zeros(len(mols))
    for k, (m, o) in enumerate(zip(mols, orders)):
        t = m['truth']
        if t < len(o):
            out[k] = 1.0 / (o.index(t) + 1)
    return out


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    scores = json.loads((OUT / 'nlc_scores.json').read_text(encoding='utf-8'))
    for m in mols:
        m['nlc'] = scores.get(m['mid'], dict(score=None, strength=0.0, fired_pop=False))
    POP = {
        'CLEAN': [m for m in mols if not m['truth_in_msg']],
        'NOT_TRAIN': [m for m in mols if not m['truth_in_msg_train']],
    }
    rng = np.random.default_rng(7)

    for pname, rows in POP.items():
        print('=' * 100)
        print(pname, len(rows))
        idx0 = [list(range(len(m['smis']))) for m in rows]
        kz = [fuse_on(m, o, (0.5, 0.5)) for m, o in zip(rows, idx0)]
        fires = []
        for m, o in zip(rows, idx0):
            _, ch = nlc_on(m, o, m['nlc'])
            fires.append(ch)
        rr_kz = rrs(rows, kz)
        print(f'  NLC fires {sum(fires)} / {len(rows)}; '
              f'truth in top-25 in fire group {sum(1 for m, f in zip(rows, fires) if f and m["truth_in_window"])}')

        drew = rng.integers(0, len(rows), size=(10000, len(rows)))

        for lam in ((0.5, 0.85), (0.5, 1.0)):
            fused = [fuse_on(m, o, lam) for m, o in zip(rows, idx0)]
            before = [fuse_on(m, nlc_on(m, o, m['nlc'])[0], lam) for m, o in zip(rows, idx0)]
            after = [nlc_on(m, f, m['nlc'])[0] for m, f in zip(rows, fused)]
            r_f, r_b, r_a = rrs(rows, fused), rrs(rows, before), rrs(rows, after)
            print(f'\n  lambda {lam}')
            for label, sel in (('NLC fires', [i for i, f in enumerate(fires) if f]),
                               ('NLC silent', [i for i, f in enumerate(fires) if not f])):
                sel = np.array(sel)
                if not len(sel):
                    continue
                d = (r_b[sel].mean(), r_f[sel].mean(), r_a[sel].mean())
                db = r_b[sel].mean() - r_f[sel].mean()
                da = r_a[sel].mean() - r_f[sel].mean()
                # paired bootstrap within the group
                bsel = sel[rng.integers(0, len(sel), size=(4000, len(sel)))]
                cib = np.percentile((r_b[bsel] - r_f[bsel]).mean(axis=1), [2.5, 97.5])
                cia = np.percentile((r_a[bsel] - r_f[bsel]).mean(axis=1), [2.5, 97.5])
                print(f'    {label:11s} n={len(sel):4d}  fused {d[1]:.4f}  before {d[0]:.4f} ({db:+.4f} '
                      f'[{cib[0]:+.4f},{cib[1]:+.4f}])  after {d[2]:.4f} ({da:+.4f} [{cia[0]:+.4f},{cia[1]:+.4f}])')

        # stack vs stack
        b85 = [fuse_on(m, nlc_on(m, o, m['nlc'])[0], (0.5, 0.85)) for m, o in zip(rows, idx0)]
        b100 = [fuse_on(m, nlc_on(m, o, m['nlc'])[0], (0.5, 1.0)) for m, o in zip(rows, idx0)]
        b125 = [fuse_on(m, nlc_on(m, o, m['nlc'])[0], (0.5, 1.25)) for m, o in zip(rows, idx0)]
        r85, r100, r125 = rrs(rows, b85), rrs(rows, b100), rrs(rows, b125)
        d = (r100 - r85)[drew].mean(axis=1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f'\n  [0.5,1.0] stack minus [0.5,0.85] stack: {r100.mean()-r85.mean():+.4f} '
              f'[{lo:+.4f},{hi:+.4f}]  P(<=0)={float((d<=0).mean()):.3f}')
        d = (r125 - r100)[drew].mean(axis=1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f'  [0.5,1.25] stack minus [0.5,1.0] stack: {r125.mean()-r100.mean():+.4f} '
              f'[{lo:+.4f},{hi:+.4f}]  P(<=0)={float((d<=0).mean()):.3f}')

        # rank-1 detail for the deployed (before) order
        print('\n  rank-1 vs kz (deployed NLC->fusion order):')
        for lam in ((0.5, 0.85), (0.5, 1.0)):
            b = [fuse_on(m, nlc_on(m, o, m['nlc'])[0], lam) for m, o in zip(rows, idx0)]
            fix = sum(1 for m, o, k in zip(rows, b, kz) if o[0] == m['truth'] and m['truth'] < len(o) and not (k[0] == m['truth']))
            brk = sum(1 for m, o, k in zip(rows, b, kz) if not (o[0] == m['truth']) and m['truth'] < len(o) and k[0] == m['truth'])
            print(f'    {lam}: fixed {fix}  broken {brk}  net {fix-brk:+d}')


if __name__ == '__main__':
    main()
