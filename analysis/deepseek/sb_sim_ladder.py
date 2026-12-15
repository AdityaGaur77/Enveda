"""STRONGBASE ladder: the same arms on bases of increasing strength.

Base(lam0) = the pipeline's own pre-fusion list re-ordered by its own GLACIER score at weight lam0. lam0 therefore
sets how strong the list the cell receives is, and the arm deltas are measured on that base. This is the cleanest
way to ask the question the board answers: at what base strength do the fusion arms stop paying?

    lam0 0.5  -> base ~top1 26 %, MRR 0.57   (weaker than the board's input)
    lam0 1.5  -> base ~top1 55 %, MRR 0.73   (the submitted list)
The board's input sits near top1 44 % (the whole cell is worth only +0.003 on the board, so the 0.511 base must
already put the truth first ~44 % of the time).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/strongbase'
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

NBOOT = 5000
LAM0 = (0.35, 0.5, 0.85, 1.0, 1.5)
ARMS = [('GL 0.85', 0.85, 0, 25), ('GL 1.0', 1.0, 0, 25), ('GL 0.65', 0.65, 0, 25),
        ('prior 1/(i+2)', 0.5, 1, 25), ('top_n 40', 0.5, 0, None)]


def main():
    fs = sorted(glob.glob(str(ROOT / 'work/out_v66-sim*/rank_rows.parquet')))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    mols = []
    for mid, g in d.groupby('mid', sort=True):
        g = g.sort_values('fused_rank')
        t = g[g.is_truth == 1]
        if len(t) != 1:
            continue
        smis = g.smiles.tolist()
        mols.append(dict(
            smis=smis, truth=t.smiles.iloc[0], n=len(smis),
            s2k=dict(zip(smis, g.key.tolist())),
            s2f=dict(zip(smis, g.formula.tolist())),
            s2gl=dict(zip(smis, g.gl.where(g.gl.notna(), None).tolist())),
        ))

    log = []

    def P(s=''):
        print(s)
        log.append(s)

    def run(m, order, lam, koff=0, top=25):
        order = list(order)
        sc = [1.0 / (koff + i + 1) for i in range(len(order))]
        tn = len(order) if top is None else min(top, len(order))
        o = gl_fuse.rerank_multi(order, [m['s2k'][s] for s in order], sc, [m['s2f'][s] for s in order],
                                 [m['s2gl']], [float(lam)], top_n=tn, min_covered=2)
        return [order[i] for i in o]

    def rr(orders):
        out = np.zeros(len(mols))
        for k, (m, o) in enumerate(zip(mols, orders)):
            if m['truth'] in o:
                p = o.index(m['truth'])
                if p < 25:
                    out[k] = 1.0 / (p + 1)
        return out

    def t1(orders):
        return float(np.mean([1.0 if o[0] == m['truth'] else 0.0 for m, o in zip(mols, orders)]))

    rng = np.random.default_rng(11)
    draws = rng.integers(0, len(mols), size=(NBOOT, len(mols)))

    P('=' * 130)
    P('arm delta vs kz [0.5,0.5] on the SAME base, as the base gets stronger (v66 SIM, SIM_DETRAIN=1, n=%d)' % len(mols))
    P('=' * 130)
    P(f'{"base lam0":>10} {"base MRR":>9} {"base top1":>10} {"mass 2-25":>10} | '
      + ' '.join(f'{a[0]:>15}' for a in ARMS))
    for lam0 in LAM0:
        bases = [run(m, m['smis'], lam0, top=None) for m in mols]
        rb = rr(bases)
        kz = [run(m, b, 0.5) for m, b in zip(mols, bases)]
        rk = rr(kz)
        bk = rk[draws].mean(axis=1)
        cells = []
        for label, lam, koff, top in ARMS:
            o = [run(m, b, lam, koff=koff, top=top) for m, b in zip(mols, bases)]
            r = rr(o)
            dd = r[draws].mean(axis=1) - bk
            lo, hi = np.percentile(dd, [2.5, 97.5])
            mark = '*' if lo > 0 else ('-' if hi < 0 else ' ')
            cells.append(f'{r.mean() - rk.mean():+.4f}{mark}')
        P(f'{lam0:10.2f} {rb.mean():9.4f} {t1(bases):10.4f} {rb.mean() - t1(bases):10.4f} | '
          + ' '.join(f'{c:>15}' for c in cells))
    P('')
    P('* CI lower > 0, - CI upper < 0, blank straddles 0 (95 % paired bootstrap over molecules, 5,000 draws).')
    P('board: the whole cell is worth +0.003 (0.511 -> 0.514); GL 1.5 -> 0.65 = -0.001; top40 tie; every knob ties.')
    (OUT / 'ladder.txt').write_text('\n'.join(log) + '\n', encoding='utf-8')
    print('wrote', OUT / 'ladder.txt')


if __name__ == '__main__':
    main()
