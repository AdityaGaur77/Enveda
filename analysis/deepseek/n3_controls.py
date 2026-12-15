"""Controls for the near-tie gated rule: gated jitter, shuffle, overlap, per-list detail."""
import sys, numpy as np, collections
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, zlist, halves, K
from a_lists import rr, after

D, F = build(); N = len(D); h = halves(D)
idx = {d['qk']: i for i, d in enumerate(D)}

def rule(D, key, sign, eps, delta, jmax=K):
    res = []
    for d in D:
        if len(d['L']) < 2 or d['base'][0] - d['base'][1] >= eps: continue
        z = sign * zlist(F[d['qk']][key])
        j = int(np.argmax(z[1:min(jmax + 1, len(z))])) + 1
        if z[j] - z[0] > delta:
            res.append((d['qk'], j, after(d, j) - rr(d['t']), d['t']))
    return res

def jit_gated(D, eps, nf, draws=3000, seed=0, jmax=K):
    G = [d for d in D if len(d['L']) > 1 and d['base'][0] - d['base'][1] < eps]
    rng = np.random.default_rng(seed); out = np.empty(draws)
    for k in range(draws):
        pick = rng.choice(len(G), size=min(nf, len(G)), replace=False); g = 0.
        for i in pick:
            d = G[i]; j = int(rng.integers(1, min(jmax, len(d['L']) - 1) + 1))
            g += after(d, j) - rr(d['t'])
        out[k] = g / N
    return out

print('gate/rule                    fires resc brk   gain     fit    test   jit95(gated)  shuf95')
for eps in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
    G = [d for d in D if len(d['L']) > 1 and d['base'][0] - d['base'][1] < eps]
    for key, sign in (('hbd', -1), ('pop', 1), ('tpsa', -1), ('m_nfrag', -1)):
        # delta 0 fixed (no fit selection -> no fit-half overfit for the gate)
        res = rule(D, key, sign, eps, 0.0)
        g = sum(x[2] for x in res) / N
        gf = sum(x[2] for x in res if h[idx[x[0]]] == 0) / max(1, int((h == 0).sum()))
        gt = sum(x[2] for x in res if h[idx[x[0]]] == 1) / max(1, int((h == 1).sum()))
        jg = jit_gated(D, eps, len(res))
        # shuffle control: permute feature within gated lists, same delta, same fire selection
        rng = np.random.default_rng(3); sh = np.empty(300)
        for s in range(300):
            tot = 0.
            for d in G:
                z = sign * zlist(F[d['qk']][key]); z = rng.permutation(z)
                j = int(np.argmax(z[1:min(K + 1, len(z))])) + 1
                if z[j] - z[0] > 0: tot += after(d, j) - rr(d['t'])
            sh[s] = tot / N
        print(f'eps={eps:<4} {key:8s}{sign:+d} d0  {len(res):4d} {sum(1 for x in res if x[3]==x[1]+1):4d} '
              f'{sum(1 for x in res if x[3]==1):3d} {g:+.4f} {gf:+.4f} {gt:+.4f} '
              f'{np.percentile(jg,95):+.4f}       {np.percentile(sh,95):+.4f}   nG={len(G)}')

# detail for the best hbd rule
print('\nhbd -1 eps .2 fires:')
for x in rule(D, 'hbd', -1, 0.2, 0.0):
    print('  ', x)
print('\ncorr z(hbd) vs z(pop) in gated lists:')
cs = []
for d in D:
    if len(d['L']) < 2 or d['base'][0] - d['base'][1] >= 0.2: continue
    a = zlist(F[d['qk']]['hbd']); b = zlist(F[d['qk']]['pop'])
    cs.append(np.corrcoef(a, b)[0, 1])
print('  mean corr', np.nanmean(cs), 'n', len(cs))
