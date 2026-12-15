"""Lam robustness of the negative screen + power numbers."""
import sys, numpy as np
sys.path.insert(0, 'analysis/deepseek')
import n3_harness as H
from n3_harness import promote, price, stats, pick_delta, jitter, halves, zlist
from a_lists import rr, after

for lam in (0.0, 0.15, 0.25, 0.40):
    D = H.load_r5(lam); F = H.build(lam)[1]
    N = len(D)
    base = sum(rr(d['t']) for d in D) / N
    # assume cache keys match
    out = []
    for key, sign in (('hbd', -1), ('tpsa', -1), ('m_cal', 1), ('m_frac', 1), ('rot', -1)):
        if key not in F[D[0]['qk']]:
            continue
        _, dl, _ = pick_delta(D, F, key, sign)
        r = promote(D, F, key, dl, sign)
        out.append((key, sign, round(price(D, r), 4), stats(D, r)['fires']))
    print(f'lam {lam}: N {N} base {base:.4f}  ' + '  '.join(f'{k}{s:+d} {g:+.4f}({n})' for k, s, g, n in out))

D = H.load_r5(0.25); N = len(D)
rrv = np.array([rr(d['t']) for d in D])
print(f'\nper-list rr mean {rrv.mean():.4f} sd {rrv.std():.4f}  SE(mean) {rrv.std()/np.sqrt(N):.4f}')
print('bench equivalent of board +0.004 is +0.0154 MRR (r2b: 3.0 units / 195). '
      f'that is {0.0154/(rrv.std()/np.sqrt(N)):.2f} SE here -> unresolvable on 116 lists.')
