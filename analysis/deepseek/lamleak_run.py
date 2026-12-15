"""LAMLEAK step 2: the 5a lambda table re-run on MSG-clean subsets.

Rows exactly as p514_bench5.py (kz order [ice=metfrag, gl=glacier], inverse base, top_n=all, min_covered=2),
plus the context rows that 5a reports. For every lambda and every molecule we store the rank of the truth, so the
subsets can be compared paired (same rows) and split into fixed/broken.

Writes analysis/deepseek/work/lamleak/runs.json + prints the tables.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

REG = [
    ('kz        [0.5, 0.5]', (0.5, 0.5)),
    ('GL-heavy  [0.65, 0.65]', (0.65, 0.65)),
    ('GL-heavy  [0.5, 0.85]', (0.5, 0.85)),
    ('GL-heavy  [0.5, 1.0]', (0.5, 1.0)),
    ('GL-heavy  [0.5, 1.25]', (0.5, 1.25)),
    ('GL-heavy  [0.5, 1.5]', (0.5, 1.5)),
    ('ICE-heavy [1.25, 0.5]', (1.25, 0.5)),
    ('GL-heavy  [0.35, 0.65]', (0.35, 0.65)),
    ('ICE-heavy [0.65, 0.35]', (0.65, 0.35)),
]


def ranks_for(m, lam):
    n = len(m['smis'])
    b = [1.0 / (i + 1) for i in range(n)]
    cols = [m['sc']['metfrag'], m['sc']['glacier']]        # kz order: [ice, gl]
    order = gl_fuse.rerank_multi(m['smis'], None, b, m['fms'], cols, list(lam), top_n=n, min_covered=2)
    t = m['truth']
    pos = order.index(t) + 1 if t in order else None
    return pos, order


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    n = len(mols)
    # per-molecule rank per lambda
    for m in mols:
        m['rk'] = {}
        for name, lam in REG:
            pos, order = ranks_for(m, lam)
            m['rk'][name] = dict(rank=pos, top1=(order[0] == m['truth']))

    def subset(pred):
        return [m for m in mols if pred(m)]

    S = {
        'ALL (1,387)': mols,
        'CLEAN truth not in MSG': subset(lambda m: not m['truth_in_msg']),
        'MSG train': subset(lambda m: m['truth_in_msg_train']),
        'MSG val/test': subset(lambda m: m['truth_in_msg'] and not m['truth_in_msg_train']),
        'STRICT clean (truth & rivals out of MSG)': subset(lambda m: not m['truth_in_msg'] and m['n_rivals_msg'] == 0),
    }

    out = {}
    for sname, rows in S.items():
        sn = len(rows)
        cov = [m for m in rows if m['truth_in_window']]
        base = REG[0][0]
        rec = {}
        for name, lam in REG:
            rr = [(1.0 / m['rk'][name]['rank']) if m['rk'][name]['rank'] else 0.0 for m in rows]
            rrc = [(1.0 / m['rk'][name]['rank']) if m['rk'][name]['rank'] else 0.0 for m in cov]
            n1 = sum(1 for m in rows if m['rk'][name]['top1'])
            fxd = sum(1 for m in rows if m['rk'][name]['top1'] and not m['rk'][base]['top1'])
            brk = sum(1 for m in rows if not m['rk'][name]['top1'] and m['rk'][base]['top1'])
            rec[name] = dict(mrr=float(np.mean(rr)), mrr_cov=float(np.mean(rrc)) if cov else float('nan'),
                             rank1=n1, fixed=fxd, broken=brk,
                             n=sn, n_cov=len(cov))
        b_mrr = rec[base]['mrr']
        b_cov = rec[base]['mrr_cov']
        for name, _ in REG:
            rec[name]['dmrr'] = rec[name]['mrr'] - b_mrr
            rec[name]['dmrr_cov'] = rec[name]['mrr_cov'] - b_cov
        out[sname] = rec

        print(f'\n########## {sname}: n={sn}, rankable={len(cov)}  (MRR denominator n)')
        print(f'  {"lambda":24s} {"MRR":>7s} {"dMRR":>8s} {"MRRcov":>7s} {"dMRRc":>8s} {"r1":>5s} {"+fix":>5s} {"-brk":>5s}')
        for name, _ in REG:
            r = rec[name]
            print(f'  {name:24s} {r["mrr"]:7.4f} {r["dmrr"]:+8.4f} {r["mrr_cov"]:7.4f} '
                  f'{r["dmrr_cov"]:+8.4f} {r["rank1"]:5d} {r["fixed"]:5d} {r["broken"]:5d}')

    # paired bootstrap on dMRR (clean subset), vs kz
    clean = S['CLEAN truth not in MSG']
    rng = np.random.default_rng(0)
    base = REG[0][0]
    print('\n########## paired bootstrap, CLEAN subset, dMRR vs kz (2,000 draws)')
    idx = np.arange(len(clean))
    draws = [rng.choice(idx, size=len(idx), replace=True) for _ in range(2000)]

    def rr_of(m, name):
        return (1.0 / m['rk'][name]['rank']) if m['rk'][name]['rank'] else 0.0

    base_rr = np.array([rr_of(m, base) for m in clean])
    boot = {}
    for name, _ in REG[1:]:
        x = np.array([rr_of(m, name) for m in clean])
        d = np.array([(x[b] - base_rr[b]).mean() for b in draws])
        lo, hi = np.percentile(d, [2.5, 97.5])
        pneg = float((d <= 0).mean())
        boot[name] = dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), p_le0=pneg)
        print(f'  {name:24s} dMRR {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(d<=0)={pneg:.3f}')
    out['_bootstrap_clean'] = boot
    out['_meta'] = dict(n=mols.__len__(), reg=[(a, list(b)) for a, b in REG])

    p = ROOT / 'analysis/deepseek/work/lamleak/runs.json'
    p.write_text(json.dumps(out, indent=1), encoding='utf-8')
    print('\nwrote', p)


if __name__ == '__main__':
    main()
