"""Final numbers for the report: gate-only baselines, p-values, tail-reorder shuffle controls."""
import sys, numpy as np
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, zlist, halves, K
from a_lists import rr, after

D, F = build(); N = len(D); h = halves(D)
idx = {d['qk']: i for i, d in enumerate(D)}

# --- 1. HBD near-tie promotion (min-HBD in ranks 2..24, gate base gap < .2) ---
def rule(key, sign, eps, delta=0.0):
    res = []
    for d in D:
        if len(d['L']) < 2 or d['base'][0] - d['base'][1] >= eps: continue
        z = sign * zlist(F[d['qk']][key])
        j = int(np.argmax(z[1:min(K + 1, len(z))])) + 1
        if z[j] - z[0] > delta: res.append((d['qk'], j, after(d, j) - rr(d['t']), d['t']))
    return res
res = rule('hbd', -1, 0.2)
g = sum(x[2] for x in res) / N
G = [d for d in D if len(d['L']) > 1 and d['base'][0] - d['base'][1] < 0.2]
rng = np.random.default_rng(11); draws = 20000; sim = np.empty(draws)
for k in range(draws):
    pick = rng.choice(len(G), len(res), replace=False); gg = 0.
    for i in pick:
        d = G[i]; j = int(rng.integers(1, min(K, len(d['L']) - 1) + 1)); gg += after(d, j) - rr(d['t'])
    sim[k] = gg / N
print(f'rule hbd gate.2: fires {len(res)} gain {g:+.4f}  gated-jitter mean {sim.mean():+.4f} p95 {np.percentile(sim,95):+.4f} '
      f'p(>=gain) {float((sim >= g).mean()):.4f}')
gate_all = sum(after(d, 1) - rr(d['t']) for d in G) / N
print(f'gate-only swap-all-12 baseline {gate_all:+.4f}   feature adds {g-gate_all:+.4f}')

# per-feature catch of the 3 near-tie rank-2 truths
t2 = [d for d in G if d['t'] == 2]
print('near-tie (eps .2) lists with t=2:', len(t2))
for key, sign in (('hbd', -1), ('tpsa', -1), ('rot', -1), ('pop', 1), ('san', -1), ('nn', -1), ('aro', 1)):
    hit = 0
    for d in t2:
        z = sign * zlist(F[d['qk']][key]); j = int(np.argmax(z[1:min(K + 1, len(z))])) + 1
        hit += (j == 1)
    print(f'  {key}{sign:+d}: catches {hit}/3')

# --- 2. tail reorder shuffle controls ---
def tail_gain(key, sign, mode='sort'):
    tot = 0.
    for d in D:
        t = d['t']
        if t == 0: continue
        z = sign * zlist(F[d['qk']][key]); n = len(d['L']); tail = list(range(1, min(K + 1, n)))
        if mode == 'sort':
            order = [0] + sorted(tail, key=lambda i: -z[i])
        else:
            j = max(tail, key=lambda i: z[i]); order = [0, j] + [i for i in tail if i != j]
        pos = order.index(t - 1) + 1
        tot += rr(pos) - rr(t)
    return tot / N
for key, sign in (('aro', 1), ('spiro', 1), ('hbd', -1), ('m_frac', 1)):
    for mode in ('sort', 'best2'):
        obs = tail_gain(key, sign, mode)
        rng = np.random.default_rng(5); sh = np.empty(500)
        for s in range(500):
            tot = 0.
            for d in D:
                t = d['t']
                if t == 0: continue
                z = sign * zlist(F[d['qk']][key]); z = rng.permutation(z); n = len(d['L']); tail = list(range(1, min(K + 1, n)))
                if mode == 'sort': order = [0] + sorted(tail, key=lambda i: -z[i])
                else:
                    j = max(tail, key=lambda i: z[i]); order = [0, j] + [i for i in tail if i != j]
                tot += rr(order.index(t - 1) + 1) - rr(t)
            sh[s] = tot / N
        print(f'tail {mode:5s} {key:8s}{sign:+d}: gain {obs:+.4f}  shuffle mean {sh.mean():+.4f} p95 {np.percentile(sh,95):+.4f}')
