"""Minimal form: swap 1<->2 in near-tie lists on a fixed-chemistry feature."""
import sys, numpy as np
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, zlist, halves
from a_lists import rr, after

D, F = build(); N = len(D); h = halves(D)
idx = {d['qk']: i for i, d in enumerate(D)}

def swap12(D, key, sign, eps):
    res = []
    for d in D:
        if len(d['L']) < 2 or d['base'][0] - d['base'][1] >= eps: continue
        z = sign * zlist(F[d['qk']][key])
        if z[1] - z[0] <= 0: continue
        res.append((d['qk'], 1, after(d, 1) - rr(d['t']), d['t']))
    return res

def boot(gains, draws=5000, seed=0):
    rng = np.random.default_rng(seed); g = np.array(gains)
    s = np.array([g[rng.integers(0, len(g), len(g))].sum() / len(g) for _ in range(draws)])
    return np.percentile(s, [2.5, 50, 97.5])

print('swap12 in near-tie, feature prefers rank2:')
print(f'{"feat":18s} sg  eps fires resc brk   gain     fit    test      boot95')
best = []
for key in ['hbd', 'tpsa', 'pop', 'san', 'rot', 'hba', 'fsp3', 'm_frac', 'm_cal', 'nn']:
    for sign in (1, -1):
        for eps in (0.1, 0.2, 0.3, 0.5):
            res = swap12(D, key, sign, eps)
            if len(res) < 4: continue
            gains = np.zeros(N)
            for qk, j, g, t in res: gains[idx[qk]] = g
            g = gains.sum() / N
            gf = gains[[i for i in range(N) if h[i] == 0]].sum() / max(1, (h == 0).sum())
            gt = gains[[i for i in range(N) if h[i] == 1]].sum() / max(1, (h == 1).sum())
            ci = boot(gains)
            best.append((g, key, sign, eps, len(res), sum(1 for x in res if x[3] == 2), sum(1 for x in res if x[3] == 1), gf, gt, ci))
best.sort(key=lambda x: -x[0])
for g, key, sign, eps, nf, resc, brk, gf, gt, ci in best[:20]:
    print(f'{key:18s} {sign:+d} {eps:.1f} {nf:4d} {resc:4d} {brk:3d} {g:+.4f} {gf:+.4f} {gt:+.4f}  [{ci[0]:+.4f},{ci[2]:+.4f}]')
