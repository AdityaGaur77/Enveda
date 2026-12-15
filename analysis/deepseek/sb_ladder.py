"""STRONGBASE ladder: how the fusion cell's value dies as the base gets stronger.

One knob: w, the weight on the neural rank in the pre-fusion consensus
    base = 1/(3 + rank_pop) + w/(3 + rank_nn)
w = 0 is exactly the old bench's base (popularity order, kz MRR 0.4292 clean). w -> large is the neural model
alone. For each rung we report the base itself, kz fusion on it, and each single-change arm, on CLEAN and
NOT_TRAIN. The point is the *trend*, and where the hidden board's rank shape (44.0 % rank 1, MRR mass 0.041 in
ranks 2-25) sits on it.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/strongbase'
sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402
from p514_bench2 import build  # noqa: E402

W_RUNGS = (0.0, 0.25, 0.5, 0.75, 1.5, 3.0)
NBOOT = 4000
K = 3.0


def main():
    lam = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    flags = {m['mid']: (not m['truth_in_msg'], not m['truth_in_msg_train']) for m in lam}
    nn = json.loads((OUT / 'neural.json').read_text(encoding='utf-8'))
    mols = []
    for m in build(25):
        if m['mid'] not in flags:
            continue
        s = nn.get(m['mid'], {})
        n = len(m['smis'])
        nsc = np.array([np.nan if s.get(x) is None else float(s[x][2]) for x in m['smis']], float)
        rn = np.argsort(np.argsort(-np.nan_to_num(nsc, nan=-1e9), kind='stable'), kind='stable') + 1.0
        mols.append(dict(m=m, rn=rn, rp=np.arange(1, n + 1, dtype=float),
                         clean=flags[m['mid']][0], not_train=flags[m['mid']][1]))
    print(f'molecules {len(mols)}  clean {sum(x["clean"] for x in mols)}  '
          f'not_train {sum(x["not_train"] for x in mols)}')

    def fuse(m, order, lam_, koff=0):
        n = len(order)
        return gl_fuse.rerank_multi([m['smis'][i] for i in order], None,
                                    [1.0 / (koff + i + 1) for i in range(n)],
                                    [m['fms'][i] for i in order],
                                    [m['sc']['metfrag'], m['sc']['glacier']], list(lam_),
                                    top_n=n, min_covered=2)

    def rr(rows, orders):
        out = np.zeros(len(rows))
        for k, (r, o) in enumerate(zip(rows, orders)):
            t = r['m']['truth']
            if t in o and o.index(t) < 25:
                out[k] = 1.0 / (o.index(t) + 1)
        return out

    def t1(rows, orders):
        return float(np.mean([1.0 if o[0] == r['m']['truth'] else 0.0 for r, o in zip(rows, orders)]))

    log = []

    def P(s=''):
        print(s)
        log.append(s)

    for pname in ('CLEAN', 'NOT_TRAIN'):
        rows = [x for x in mols if x['clean']] if pname == 'CLEAN' else [x for x in mols if x['not_train']]
        P('=' * 132)
        P(f'{pname}  n={len(rows)}')
        P('=' * 132)
        P(f'{"w":>5}  {"base MRR":>8} {"base top1":>9} {"mass 2-25":>9} | '
          f'{"kz MRR":>8} {"kz top1":>8} {"fusion":>8} | {"[.5,.85]":>9} {"[.5,1.0]":>9} {"[.65,.5]":>9} '
          f'{"[.65,.65]":>9} {"1/(i+2)":>9} {"NLC":>9}')
        rng = np.random.default_rng(11)
        draws = rng.integers(0, len(rows), size=(NBOOT, len(rows)))
        for w in W_RUNGS:
            base_o, kz_o, arms = [], [], {k: [] for k in ('g85', 'g100', 'i065', 'p6565', 'pr2', 'nlc')}
            nlc = json.loads((ROOT / 'analysis/deepseek/work/stack/nlc_scores.json').read_text(encoding='utf-8'))
            cell = (ROOT / 'analysis/deepseek/nlc_patch_new.txt').read_text(encoding='utf-8')
            NS = {}
            exec(compile(cell[:cell.index('def _nlc_apply')], 'nlc_cell', 'exec'), NS)
            NS['NLC_RANK1'] = False
            NS['NLC_W'] = 1.0
            for r in rows:
                m = r['m']
                sc = 1.0 / (K + r['rp']) + w / (K + r['rn'])
                o = list(np.lexsort((np.arange(len(sc)), -sc)))
                base_o.append(o)
                kz_o.append(fuse(m, o, (0.5, 0.5)))
                arms['g85'].append(fuse(m, o, (0.5, 0.85)))
                arms['g100'].append(fuse(m, o, (0.5, 1.0)))
                arms['i065'].append(fuse(m, o, (0.65, 0.5)))
                arms['p6565'].append(fuse(m, o, (0.65, 0.65)))
                arms['pr2'].append(fuse(m, o, (0.5, 0.5), koff=1))
                rec = nlc.get(m['mid'])
                if rec and rec.get('score'):
                    smis = [m['smis'][i] for i in o]
                    smap = dict(zip(m['smis'], rec['score']))
                    sv = [0.0 if smap.get(s) is None else float(smap[s]) for s in smis]
                    new, _ = NS['nlc_rerank'](smis, sv, rec.get('strength', 0.0), False)
                    pos = {}
                    for i, s in enumerate(smis):
                        pos.setdefault(s, []).append(i)
                    o2 = [o[i] for s in new for i in [pos[s].pop(0)]]
                    arms['nlc'].append(fuse(m, o2, (0.5, 0.5)))
                else:
                    arms['nlc'].append(fuse(m, o, (0.5, 0.5)))
            rb, rk = rr(rows, base_o), rr(rows, kz_o)
            cells = []
            for key in ('g85', 'g100', 'i065', 'p6565', 'pr2', 'nlc'):
                d = rr(rows, arms[key])[draws].mean(axis=1) - rk[draws].mean(axis=1)
                lo, hi = np.percentile(d, [2.5, 97.5])
                cells.append(f'{d.mean():+.4f}')
                cells[-1] += '*' if lo > 0 else ('-' if hi < 0 else ' ')
            P(f'{w:5.2f}  {rb.mean():8.4f} {t1(rows, base_o):9.4f} {rb.mean() - t1(rows, base_o):9.4f} | '
              f'{rk.mean():8.4f} {t1(rows, kz_o):8.4f} {rk.mean() - rb.mean():+8.4f} | ' + ' '.join(f'{c:>9}' for c in cells))
        P('')
        P('  * = 95 % paired-bootstrap CI lower bound > 0;  - = CI upper bound < 0;  blank = straddles 0.')
        P('  hidden board shape for comparison:  rank1 44.0 %, MRR mass in ranks 2-25 = 0.041 (0.037 + 0.004)')
        P('')
    (OUT / 'ladder.txt').write_text('\n'.join(log) + '\n', encoding='utf-8')
    print('wrote', OUT / 'ladder.txt')


if __name__ == '__main__':
    main()
