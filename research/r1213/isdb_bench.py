"""Price ISDB rules on the leak-free 209 timsTOF NP bench (web1208: full same-formula COCONUT pools, V10/V9/CP/V11 scores).
Base order = neural z-sum .48/.22/.16/.14 (z over the pool). Rules (all same-formula, like the bench pools):
  VOTE  : among base ranks 1..K the ISDB-best covered candidate j != leader; leader covered; cos_j >= C and cos_j - cos_lead >= D
          -> j to rank 1.
  VOTEU : as VOTE but the leader may be uncovered (then cos_lead := 0) -> membership-tainted, shown for contrast.
  INS2  : the ISDB-best covered pool member j with base rank > 5; cos_j >= C; cos_j - (2nd best covered cos) >= D -> j to rank 2.
Unit = MRR@25 sum over lists (1 rank-1 flip = 1.0). Control: cosines permuted among the COVERED members of each list (keeps who is
covered = membership, destroys the spectrum match), 300 draws. Halves by md5(qk).
Out: research/r1213/isdb_bench.json, research/r1213/isdb_bench_rows.pkl"""
import sys, pickle, json, hashlib, numpy as np, pandas as pd
sys.path.insert(0, 'research/r1213'); import isdb_core as ic
W = 'analysis/deepseek/work/'; WT = dict(v10=.48, v9=.22, cp=.16, v11=.14)
P = ic.Pack('research/r1213/pack')
R = pickle.load(open(W + 'web1208_np_scores.pkl', 'rb'))['rows']
SP = pd.read_parquet(W + 'web1208_np_spectra.parquet'); SPg = {k: g for k, g in SP.groupby('key')}
def z(v):
    v = np.asarray(v, float); m = np.isfinite(v)
    if m.sum() < 2 or np.std(v[m]) == 0: return np.zeros(len(v))
    return np.where(m, (v - v[m].mean()) / v[m].std(), 0.0)
L = []
for x in R:
    k = list(x['keys'])
    if x['qk'] not in k or x['qk'] not in SPg: continue
    g = SPg[x['qk']]; q = ic.mol_queries([(r.adduct, r.precursor_mz, r.mzs, r.its) for r in g.itertuples()])
    if not q: continue
    ks = [m for m in WT if np.isfinite(np.asarray(x[m], float)).any()]
    base = sum(WT[m] * z(x[m]) for m in ks) / sum(WT[m] for m in ks)
    cos = np.array([ic.isdb_cos(P, q, c) for c in k])
    L.append(dict(qk=x['qk'], h=int(hashlib.md5(x['qk'].encode()).hexdigest(), 16) % 2, o=np.argsort(-base, kind='stable'),
                  t=k.index(x['qk']), cos=cos, n=len(k)))
pickle.dump(L, open('research/r1213/isdb_bench_rows.pkl', 'wb'))
def rr(order, t):
    r = int(np.flatnonzero(order == t)[0]) + 1; return 1 / r if r <= 25 else 0.0
def apply(d, cos, rule, C, D, K=5):
    o = d['o']; c = cos[o]
    if rule in ('VOTE', 'VOTEU'):
        top = c[:K].copy()
        if rule == 'VOTE' and not np.isfinite(top[0]): return None
        lead = top[0] if np.isfinite(top[0]) else 0.0
        if not np.isfinite(top[1:]).any(): return None
        j = 1 + int(np.nanargmax(top[1:]))
        if top[j] >= C and top[j] - lead >= D: return np.r_[o[j], np.delete(o, j)]
        return None
    ok = np.flatnonzero(np.isfinite(c))
    if len(ok) == 0: return None
    s = ok[np.argsort(-c[ok], kind='stable')]; j = s[0]; second = c[s[1]] if len(s) > 1 else 0.0
    if j >= 5 and c[j] >= C and c[j] - second >= D:
        rest = np.delete(o, j); return np.r_[rest[:1], o[j], rest[1:]]
    return None
def score(rule, C, D, cosf=None):
    g = []; hs = []
    for d in L:
        cos = d['cos'] if cosf is None else cosf(d)
        new = apply(d, cos, rule, C, D)
        if new is not None:
            g.append(rr(new, d['t']) - rr(d['o'], d['t'])); hs.append(d['h'])
    return np.array(g), np.array(hs)
rng = np.random.default_rng(0)
def perm(d):
    c = d['cos'].copy(); m = np.isfinite(c); c[m] = rng.permutation(c[m]); return c
out = dict(lists=len(L), truth_cov=round(float(np.mean([np.isfinite(d['cos'][d['t']]) for d in L])), 3),
           cand_cov=round(float(np.mean([np.isfinite(d['cos']).mean() for d in L])), 3),
           base_top1=int(sum(d['o'][0] == d['t'] for d in L)), base_mrr=round(float(sum(rr(d['o'], d['t']) for d in L)), 2),
           pool_median=int(np.median([d['n'] for d in L])))
for rule, grid in (('VOTE', [(c, dd) for c in (0.0, 0.3, 0.5) for dd in (0.05, 0.1, 0.2)]),
                   ('VOTEU', [(0.3, 0.1), (0.5, 0.1)]),
                   ('INS2', [(c, dd) for c in (0.3, 0.5, 0.6) for dd in (0.0, 0.05, 0.1)])):
    for C, D in grid:
        g, hs = score(rule, C, D)
        null = [score(rule, C, D, perm)[0].sum() for _ in range(300)]
        out[f'{rule} C{C} D{D}'] = dict(fires=len(g), fix=int((g > 0).sum()), hurt=int((g < 0).sum()), gain=round(float(g.sum()), 2),
                                        half0=round(float(g[hs == 0].sum()), 2), half1=round(float(g[hs == 1].sum()), 2),
                                        null_mean=round(float(np.mean(null)), 2), null_p95=round(float(np.quantile(null, .95)), 2))
json.dump(out, open('research/r1213/isdb_bench.json', 'w'), indent=1); print(json.dumps(out, indent=1))
