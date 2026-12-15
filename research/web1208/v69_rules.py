"""T7: realistic old-pipeline top-25 lists (v69-fair) of 195 leak-free held-out NP molecules, scored by best_validation
V-models. Arms: base order; full rerank by weights; KEEP1 + rerank 2-25; consensus rank-1 swap. md5 fit/test + jitter."""
import hashlib, itertools, pickle
import numpy as np, pandas as pd
W = 'analysis/deepseek/work/'
S = pickle.load(open(W + 'web1208_v69_scores.pkl', 'rb'))['rows']
C = pd.read_parquet(W + 'web1208_v69_cands.parquet')
def z(v):
    v = np.asarray(v, float); v = np.where(np.isfinite(v), v, np.nanmean(v) if np.isfinite(v).any() else 0); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0
Q = []
for x in S:
    g = C[C.qk == x['qk']].sort_values('final_rank')
    pos = {s_: i for i, s_ in enumerate(x['smiles'])}
    o = [pos[s_] for s_ in g.smiles]          # score rows in final_rank order
    Zs = np.stack([z(x[a]) for a in ('cp', 'v11', 'v10', 'v9')])[:, o]
    Q.append(dict(qk=x['qk'], t=np.asarray(g.is_truth) == 1, Z=Zs))
def rr(order, t):
    h = [p for p, i in enumerate(order) if t[i]]; return 1 / (h[0] + 1) if h else 0.0
def arm(q, kind, w, noise=0):
    s = w @ q['Z'] + noise; n = len(s)
    if kind == 'base': return rr(range(n), q['t'])
    if kind == 'full': return rr(np.argsort(-s, kind='stable'), q['t'])
    if kind == 'keep1': return rr([0] + list(1 + np.argsort(-s[1:], kind='stable')), q['t'])
    if kind.startswith('swap'):   # move the top-by-s member to rank 1 only if every scorer puts it above the leader
        j = int(np.argmax(s)); m = float(kind[4:] or 0)
        if j and all(q['Z'][a, j] > q['Z'][a, 0] for a in (0, 1, 2)) and s[j] - s[0] > m:
            return rr([j, 0] + [i for i in range(1, n) if i != j], q['t'])
        return rr(range(n), q['t'])
M = lambda S_, k, w, N=None: np.mean([arm(q, k, w, 0 if N is None else N[q['qk']]) for q in S_])
fit = [q for q in Q if int(hashlib.md5(q['qk'].encode()).hexdigest(), 16) % 2 == 0]; tst = [q for q in Q if q not in fit]
grid = [np.array(w) for w in itertools.product([0, .25, .5, 1], repeat=4) if sum(w) > 0]
E160 = np.array([.48, .22, .16, .14])
print('n', len(Q), 'truth in list', np.mean([q['t'].any() for q in Q]).round(3), 'base all %.3f test %.3f' % (M(Q, 'base', E160), M(tst, 'base', E160)))
for k in ('full', 'keep1', 'swap0', 'swap1', 'swap2'):
    b = max(grid, key=lambda w: M(fit, k, w))
    print(f'{k:6s} e160: all {M(Q, k, E160):.3f} test {M(tst, k, E160):.3f} | fit-best {b}: test {M(tst, k, b):.3f}')
rng = np.random.default_rng(0); jt = []
for _ in range(100):
    N = {q['qk']: rng.standard_normal(len(q['t'])) for q in Q}
    lb = max([0, .25, .5, 1, 2], key=lambda l: M(fit, 'full', E160, {k: l * v for k, v in N.items()}))
    jt.append(M(tst, 'full', E160, {k: lb * v for k, v in N.items()}))
print('jitter(full,e160) test mean %.3f p95 %.3f' % (np.mean(jt), np.quantile(jt, .95)))
