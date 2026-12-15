"""LAMLEAK step 3: the decisive subsets, paired CIs, fix/break economy and the dose-response test.

Primary population (fixed in advance): NOT_TRAIN = molecules whose truth InChIKey-14 has no MassSpecGym *train* row
(GLACIER never trained on that structure). CLEAN = truth absent from MassSpecGym under any fold (strictest).
TRAIN = truth has a MSG train row. VALTEST = truth only in MSG val/test.

Decision rule, fixed before looking at the numbers: GO if dMRR on NOT_TRAIN has a 95% paired-bootstrap CI whose lower
bound is > 0 AND the fix:break ratio on NOT_TRAIN is >= 2.0. NO-GO otherwise.

Writes analysis/deepseek/work/lamleak/run2.json and prints everything.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/lamleak'
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

REG = [
    ('kz        [0.5, 0.5]', (0.5, 0.5)),
    ('GL-heavy  [0.65, 0.65]', (0.65, 0.65)),
    ('GL-heavy  [0.5, 0.85]', (0.5, 0.85)),
    ('GL-heavy  [0.5, 1.0]', (0.5, 1.0)),
    ('GL-heavy  [0.5, 1.25]', (0.5, 1.25)),
    ('GL-heavy  [0.5, 1.5]', (0.5, 1.5)),
    ('ICE-heavy [0.35, 0.65]', (0.35, 0.65)),
]
BASE = REG[0][0]


def ranks_for(m, lam):
    n = len(m['smis'])
    b = [1.0 / (i + 1) for i in range(n)]
    cols = [m['sc']['metfrag'], m['sc']['glacier']]
    order = gl_fuse.rerank_multi(m['smis'], None, b, m['fms'], cols, list(lam), top_n=n, min_covered=2)
    t = m['truth']
    return (order.index(t) + 1 if t in order else None), order


def main():
    mols = json.loads((OUT / 'bench.json').read_text(encoding='utf-8'))
    for m in mols:
        m['rk'] = {}
        for name, lam in REG:
            pos, order = ranks_for(m, lam)
            m['rk'][name] = pos
        m['r1'] = {name: (m['rk'][name] == 1) for name, _ in REG}

    S = {
        'ALL': mols,
        'NOT_TRAIN (clean+val/test)': [m for m in mols if not m['truth_in_msg_train']],
        'CLEAN (not in MSG at all)': [m for m in mols if not m['truth_in_msg']],
        'VALTEST (MSG val/test only)': [m for m in mols if m['truth_in_msg'] and not m['truth_in_msg_train']],
        'TRAIN (MSG train)': [m for m in mols if m['truth_in_msg_train']],
    }

    def rr(m, name):
        r = m['rk'][name]
        return 1.0 / r if r else 0.0

    res = {}
    print('=' * 132)
    print(f'{"subset":30s} {"n":>5s} {"rankable":>9s}   ' +
          '  '.join(f'{n.split()[1]:>13s}' for n, _ in REG))
    print('=' * 132)
    for sname, rows in S.items():
        rec = {}
        cov = [m for m in rows if m['truth_in_window']]
        for name, _ in REG:
            rec[name] = dict(
                mrr=float(np.mean([rr(m, name) for m in rows])),
                mrr_cov=float(np.mean([rr(m, name) for m in cov])) if cov else float('nan'),
                rank1=sum(1 for m in rows if m['r1'][name]),
                fixed=sum(1 for m in rows if m['r1'][name] and not m['r1'][BASE]),
                broken=sum(1 for m in rows if not m['r1'][name] and m['r1'][BASE]),
            )
        n = len(rows)
        r1base = rec[BASE]['rank1']
        for name, _ in REG:
            r = rec[name]
            r['dmrr'] = r['mrr'] - rec[BASE]['mrr']
            r['dmrr_cov'] = r['mrr_cov'] - rec[BASE]['mrr_cov']
            r['fix_per100_headroom'] = 100.0 * r['fixed'] / max(n - r1base, 1)
            r['break_per100_correct'] = 100.0 * r['broken'] / max(r1base, 1)
            r['ratio'] = (r['fixed'] / r['broken']) if r['broken'] else float('inf')
        rec['_n'] = n
        rec['_n_cov'] = len(cov)
        res[sname] = rec

        print(f'{sname:30s} {n:5d} {len(cov):9d}')
        for name, _ in REG:
            r = rec[name]
            print(f'   {name:26s} MRR {r["mrr"]:.4f} (cov {r["mrr_cov"]:.4f})  dMRR {r["dmrr"]:+.4f} '
                  f'(cov {r["dmrr_cov"]:+.4f})  r1 {r["rank1"]:3d}  +{r["fixed"]:3d}/-{r["broken"]:3d}  '
                  f'ratio {r["ratio"]:.1f}  fix/100h {r["fix_per100_headroom"]:.1f}  brk/100c {r["break_per100_correct"]:.1f}')

    print('\n' + '=' * 60 + '\n paired bootstrap (10,000 draws), dMRR_cov vs kz\n' + '=' * 60)
    rng = np.random.default_rng(20261201)
    boot = {}
    for sname in ('NOT_TRAIN (clean+val/test)', 'CLEAN (not in MSG at all)'):
        rows = S[sname]
        base = np.array([rr(m, BASE) for m in rows])
        idx = np.arange(len(rows))
        draws = rng.integers(0, len(rows), size=(10000, len(rows)))
        print(f'\n{sname}  n={len(rows)}')
        boot[sname] = {}
        for name, _ in REG[1:]:
            x = np.array([rr(m, name) for m in rows])
            d = (x[draws] - base[draws]).mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = float((d <= 0).mean())
            boot[sname][name] = dict(mean=float(x.mean() - base.mean()), lo=float(lo), hi=float(hi), p_le0=p)
            print(f'  {name:24s} dMRR {x.mean()-base.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(d<=0)={p:.4f}')

    # mechanism: does raising lam_gl from 1.0 to 1.25 / 1.5 help only memorised structures?
    print('\n' + '=' * 60 + '\n mechanism: rank change when lam_gl goes past 1.0\n' + '=' * 60)
    lab = {tuple(v): k for k, v in REG}
    mech = {}
    for lf, lt in (((0.5, 1.0), (0.5, 1.25)), ((0.5, 1.0), (0.5, 1.5))):
        step_from, step_to = lab[lf], lab[lt]
        print(f'\n  {lf} -> {lt}   ({step_from} / {step_to})')
        for label, rows in (('TRAIN (memorised)', S['TRAIN (MSG train)']),
                            ('VALTEST (val/test)', S['VALTEST (MSG val/test only)']),
                            ('NOT_TRAIN', S['NOT_TRAIN (clean+val/test)']),
                            ('CLEAN', S['CLEAN (not in MSG at all)'])):
            up = dn = same = 0
            dsum = 0.0
            for m in rows:
                a, b = m['rk'][step_from], m['rk'][step_to]
                if not a or not b:
                    same += 1
                    continue
                dsum += (1.0 / b) - (1.0 / a)
                if b < a:
                    up += 1
                elif b > a:
                    dn += 1
                else:
                    same += 1
            n = len(rows)
            mech[f'{step_to}@{label}'] = dict(up=up, down=dn, same=same, n=n, dmrr=dsum / n)
            print(f'    {label:20s} improved {up:4d}  worsened {dn:4d}  same {same:4d}  '
                  f'({100*up/n:4.1f}% / {100*dn/n:4.1f}%)  dMRR {dsum/n:+.4f}')

    (OUT / 'run2.json').write_text(json.dumps(dict(subsets=res, boot=boot, mech=mech,
                                                   reg=[(a, list(b)) for a, b in REG]), indent=1),
                                   encoding='utf-8')
    print('\nwrote', OUT / 'run2.json')


if __name__ == '__main__':
    main()
