"""NLC / NLC + [0.5,0.85] on the pop+neural base, restricted to the molecules with cached NLC scores.

NLC needs spectra, and only 150 of the 1,387 bench molecules (95 CLEAN) have a cached score dict, so this is a
subset measurement: the same molecules are scored with and without NLC, and the kz level of that subset is printed
next to the full population so the selection bias is visible. Leak status as in sb_arms2: CLEAN / NOT_TRAIN.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/strongbase'
sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
from sb_arms2 import make, fuse, with_nlc, rr  # noqa: E402

NBOOT = 10000


def t1(mols, orders):
    return np.array([1.0 if o[0] == m['truth'] else 0.0 for m, o in zip(mols, orders)])


def main():
    lam = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    flags = {m['mid']: (not m['truth_in_msg'], not m['truth_in_msg_train']) for m in lam}
    nn = json.loads((OUT / 'neural.json').read_text(encoding='utf-8'))
    nlc = json.loads((ROOT / 'analysis/deepseek/work/stack/nlc_scores.json').read_text(encoding='utf-8'))
    mols = make(nn, flags, nlc, None, 25)
    log = []

    def P(s=''):
        print(s)
        log.append(s)

    P('NLC arms, pop+neural base, top_n 25, one change each vs kz [0.5,0.5] on the SAME molecules')
    P('coverage: cached NLC score dicts exist for 150 / 1387 molecules (95 CLEAN, 150 NOT_TRAIN)')
    P('')
    rng = np.random.default_rng(11)
    for pname in ('CLEAN', 'NOT_TRAIN'):
        full = [m for m in mols if (m['clean'] if pname == 'CLEAN' else m['not_train'])]
        rows = [m for m in full if m['nlc']]
        P(f'=== {pname}: subset n={len(rows)} of {len(full)} ===')
        kz = [fuse(m, m['order'], (0.5, 0.5)) for m in rows]
        n1 = [fuse(m, with_nlc(m, m['order'], 1.0), (0.5, 0.5)) for m in rows]
        n2 = [fuse(m, with_nlc(m, m['order'], 1.0), (0.5, 0.85)) for m in rows]
        r = rr(rows, kz)
        r1 = rr(rows, n1)
        r2 = rr(rows, n2)
        draws = rng.integers(0, len(rows), size=(NBOOT, len(rows)))
        bd = r[draws].mean(axis=1)
        P(f'  kz [0.5,0.5] (subset)      MRR {r.mean():.4f}  top1 {t1(rows, kz).mean():.4f}')
        full_kz = rr(full, [fuse(m, m['order'], (0.5, 0.5)) for m in full])
        P(f'  kz on the full population  MRR {full_kz.mean():.4f}  (selection bias {r.mean() - full_kz.mean():+.4f})')
        for label, o, rv in (('NLC -> kz', n1, r1), ('NLC -> [0.5,0.85]', n2, r2)):
            d = rv[draws].mean(axis=1) - bd
            lo, hi = np.percentile(d, [2.5, 97.5])
            fix = sum(1 for m, a, b in zip(rows, o, kz) if a[0] == m['truth'] and b[0] != m['truth'])
            brk = sum(1 for m, a, b in zip(rows, o, kz) if a[0] != m['truth'] and b[0] == m['truth'])
            P(f'  {label:26s} MRR {rv.mean():.4f}  d {rv.mean() - r.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  '
              f'top1 {t1(rows, o).mean():.4f}  +{fix}/-{brk}')
        P('')
    (OUT / 'nlc_arms.txt').write_text('\n'.join(log) + '\n', encoding='utf-8')
    print('wrote', OUT / 'nlc_arms.txt')


if __name__ == '__main__':
    main()
