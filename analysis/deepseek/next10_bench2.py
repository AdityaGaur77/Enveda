"""NEXT10 round 2: more one-change arms on the MSG-free bench (CLEAN 394 / NOT_TRAIN 541).

Everything is one change off kz's fusion call:
  kz                 _base 1/(i+1), lams [0.5,0.5], top_n 25, min_covered 2, fused order as-is
  base k=3           _base 1/(i+4)                       (RRF_OFFSET 3.0 as used by cell 0)
  base^0.75          _base 1/(i+1)**0.75
  mc=1               min_covered 1
  top_n=15           reorder only the first 15 slots
  keep leader        fused order, then rank 1 forced back to the incoming leader
  agree-gate         skip a formula group unless the two models' best member is the same
  skip pairs         skip 2-member formula groups
  lams a/b           [0.65,0.5] [0.5,0.35] [0.35,0.5] [0.5,0.65]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/next10'
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

NBOOT = 10000
TAG = 'r2'


def fuse_on(m, order, lam, mc=2, beta=1.0, koff=0, top_n=25, leader=False,
            agree=False, skip_pairs=False):
    n = len(order)
    smis2 = [m['smis'][i] for i in order]
    fms2 = [m['fms'][i] for i in order]
    b = [1.0 / (koff + i + 1) ** beta for i in range(n)]
    ice = m['sc']['metfrag']
    gl = m['sc']['glacier']
    cols = [ice, gl]
    if agree or skip_pairs or top_n < n:
        # emulate per-group filtering by pre-merging formulas of the groups we refuse to touch
        groups = {}
        for i in range(min(top_n, n)):
            groups.setdefault(fms2[i], []).append(i)
        block = set()
        for f, idx in groups.items():
            if len(idx) < 2:
                continue
            if skip_pairs and len(idx) == 2:
                block.add(f)
                continue
            if agree:
                vi = [ice.get(smis2[i]) for i in idx]
                vg = [gl.get(smis2[i]) for i in idx]
                ai = [idx[j] for j, v in enumerate(vi) if v is not None]
                ag = [idx[j] for j, v in enumerate(vg) if v is not None]
                ok = bool(ai) and bool(ag) and \
                    max(ai, key=lambda i: ice[smis2[i]]) == max(ag, key=lambda i: gl[smis2[i]])
                if not ok:
                    block.add(f)
        # make every blocked member its own singleton group so rerank_multi leaves it alone
        fms2 = [f + '\x00blocked' + str(i) if f in block else f for i, f in enumerate(fms2)]
    o2 = gl_fuse.rerank_multi(smis2, None, b, fms2, [ice, gl], list(lam), top_n=top_n, min_covered=mc)
    out = [order[i] for i in o2]
    if leader and out and out[0] != order[0]:
        j = out.index(order[0])
        out[0], out[j] = out[j], out[0]
    return out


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
        A('base k=3', koff=3)
        A('base^0.75', beta=0.75)
        A('base k=1.5', koff=-0.5)
        A('mc=1', mc=1)
        A('top_n=15', top_n=15)
        A('top_n=20', top_n=20)
        A('keep leader', leader=True)
        A('agree-gate', agree=True)
        A('skip pairs', skip_pairs=True)
        A('lams [0.65,0.5]', lam=(0.65, 0.5))
        A('lams [0.35,0.5]', lam=(0.35, 0.5))
        A('lams [0.5,0.35]', lam=(0.5, 0.35))
        A('lams [0.5,0.65]', lam=(0.5, 0.65))
        A('lams [0.5,0.0] (ICE only)', lam=(0.5, 0.0))
        A('lams [0.0,0.5] (GL only)', lam=(0.0, 0.5))
        A('agree-gate @[0.5,0.85]', agree=True, lam=(0.5, 0.85))
        A('keep leader @[0.5,0.85]', leader=True, lam=(0.5, 0.85))
        A('base k=3 @[0.5,0.85]', koff=3, lam=(0.5, 0.85))

        gs, both, agree_n, pairs = [], 0, 0, 0
        for m in rows:
            fms = m['fms'][:25]
            g = {}
            for i, f in enumerate(fms):
                g.setdefault(f, []).append(i)
            for f, idx in g.items():
                if len(idx) < 2:
                    continue
                gs.append(len(idx))
                pairs += int(len(idx) == 2)
                vi = [m['sc']['metfrag'].get(m['smis'][i]) for i in idx]
                vg = [m['sc']['glacier'].get(m['smis'][i]) for i in idx]
                ci = sum(v is not None for v in vi)
                cg = sum(v is not None for v in vg)
                both += int(ci >= 2 and cg >= 2)
                ai = [idx[j] for j, v in enumerate(vi) if v is not None]
                ag = [idx[j] for j, v in enumerate(vg) if v is not None]
                if ai and ag:
                    agree_n += int(max(ai, key=lambda i: m['sc']['metfrag'][m['smis'][i]]) ==
                                   max(ag, key=lambda i: m['sc']['glacier'][m['smis'][i]]))
        print(f'  [diag] groups {len(gs)}  mean size {np.mean(gs):.2f}  size hist '
              f'{dict(zip(*np.unique(gs, return_counts=True)))}  both-covered>=2 {both}  argmax-agree {agree_n}')

    (OUT / f'bench_{TAG}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('\nwrote', OUT / f'bench_{TAG}.json')


if __name__ == '__main__':
    main()
