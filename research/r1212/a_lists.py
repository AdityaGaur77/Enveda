"""Shared loader (r1212 A): leak-free non-example lists, pipeline-like order = neural z-sum + LAM * z(pop), top 25.
r5 clean (116 keys; 1000-deep list for the 24 deep ones, else 300) + r8 timsTOF (104; cp+v11 only).
Lists are random md5 samples of the same-formula pool, so a list may miss the truth (t = 0)."""
import pickle, json, numpy as np, pandas as pd
W = 'analysis/deepseek/work/'
NN = ('v10', 'v9', 'cp', 'v11'); WT = dict(v10=.48, v9=.22, cp=.16, v11=.14)

def fz(v):
    v = np.asarray(v, float); m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))

def load(lam=0.25, top=25):
    clean = set(pd.read_parquet(W + 'r5_clean150.parquet').key)
    R = {r['qk']: ('r5', r) for r in pickle.load(open(W + 'r5_scores_300.pkl', 'rb'))['rows'] if r['qk'] in clean}
    R.update({r['qk']: ('r5', r) for r in pickle.load(open(W + 'r5_scores_1000.pkl', 'rb'))['rows'] if r['qk'] in clean})
    R.update({r['qk']: ('r8', r) for r in pickle.load(open(W + 'r8_tims_scores_300.pkl', 'rb'))['rows']})
    pop = {}
    for f, kc in (('r5_pool_cands2_all.parquet', 'skey'), ('r5_pool_cands_tims.parquet', 'ck')):
        p = pd.read_parquet(W + f, columns=['qk', kc, 'pop'])
        pop.update({(a, b): c for a, b, c in zip(p.qk, p[kc], p['pop'])})
    out = []
    for qk, (bench, r) in R.items():
        n = len(r['keys'])
        if n < 2: continue
        ks = [k for k in NN if np.isfinite(np.asarray(r[k], float)).any()]
        Z = {k: fz(r[k]) for k in ks}; nn = sum(WT[k] * Z[k] for k in ks) / sum(WT[k] for k in ks)
        pv = np.array([pop.get((qk, k), np.nan) for k in r['keys']], float); pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0)
        zp = fz(pv); san = fz(r['san'])
        base = nn + lam * zp
        o = np.argsort(-base, kind='stable')[:top]
        keys = [r['keys'][i] for i in o]
        out.append(dict(qk=qk, bench=bench, n=n, L=keys, S=[r['smiles'][i] for i in o], nn=nn[o], pop=zp[o], san=san[o],
                        Z={k: Z[k][o] for k in ks}, base=base[o], t=keys.index(qk) + 1 if qk in keys else 0,
                        tin=qk in r['keys']))
    return out

def rr(t): return 1 / t if t >= 1 else 0.

def after(d, j):
    """MRR after moving list index j to rank 1 (others keep order)."""
    t = d['t']
    if t == 0: return 0.
    if t == j + 1: return 1.
    return rr(t + 1) if t < j + 1 else rr(t)
