"""Fit-half selection over (eps, delta, jmax) for the HBD near-tie rule, then read the test half."""
import sys, numpy as np
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, zlist, halves, K
from a_lists import rr, after
D, F = build(); N = len(D); h = halves(D)
idx = {d['qk']: i for i, d in enumerate(D)}
nfit = int((h == 0).sum()); ntest = int((h == 1).sum())

def run(key, sign, eps, delta, jmax):
    gains = np.zeros(N); fire = np.zeros(N, bool)
    for d in D:
        if len(d['L']) < 2 or d['base'][0] - d['base'][1] >= eps: continue
        z = sign * zlist(F[d['qk']][key])
        j = int(np.argmax(z[1:min(jmax + 1, len(z))])) + 1
        if z[j] - z[0] > delta:
            i = idx[d['qk']]; gains[i] = after(d, j) - rr(d['t']); fire[i] = True
    return gains, fire

print(f'{"eps":4s} {"del":4s} {"jmax":4s} fitN fire  fit      test     full')
best = None
for eps in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
    for delta in (0.0, 0.5, 1.0):
        for jmax in (4, K):
            g, fire = run('hbd', -1, eps, delta, jmax)
            fit = g[h == 0].sum() / nfit; test = g[h == 1].sum() / ntest; full = g.sum() / N
            nf = int(fire.sum()); nff = int((fire & (h == 0)).sum())
            if nf < 8: continue
            if best is None or fit > best[0]: best = (fit, eps, delta, jmax, test, full, nf)
            print(f'{eps:<4.2f} {delta:<4.1f} {jmax:<4d} {nf:4d} {nff:3d} {fit:+.4f} {test:+.4f} {full:+.4f}')
print(f'\nFIT-SELECTED: eps={best[1]} delta={best[2]} jmax={best[3]} -> fit {best[0]:+.4f} test {best[4]:+.4f} full {best[5]:+.4f} fires {best[6]}')
