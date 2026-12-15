"""Cross-formula bench, step 3: size the wrong-formula bucket on leak-free r5 clean queries (non-example).
Same-formula sample = r5_scores_300 (truth formula, up to 300 of a pool <= 2000).
Other-formula sample = xf_scores_300{,_rest} (up to 300 of every OTHER formula in the same +-10 ppm window).
Scores are compared raw across both samples (each model's raw output is per spectrum-candidate pair; z is taken over the
union). Counts are scaled to the full pools by inverse sampling rate (IPW).
Per query:
  E_same  = est. same-formula candidates above the truth   E_oth = est. other-formula candidates above the truth
  lock rank = 1 + E_same (pipeline that keeps the truth formula)   open rank = 1 + E_same + E_oth (no formula lock)
  formula-wrong = est. number of other-formula candidates above the BEST same-formula candidate >= 1
Control: the same numbers with the formula labels permuted inside each union (what a scorer with no formula signal gives).
Out: research/r1212/xf_bench.json"""
import json, pickle, hashlib, numpy as np, pandas as pd
W = 'analysis/deepseek/work/'
NN = ('v10', 'v9', 'cp', 'v11'); WT = dict(v10=.48, v9=.22, cp=.16, v11=.14)
q = pd.read_parquet(W + 'xf_queries.parquet').set_index('key')
st = json.load(open(W + 'xf_stats.json'))
S = {r['qk']: r for r in pickle.load(open(W + 'r5_scores_300.pkl', 'rb'))['rows']}
X = {}
for f in ('xf_scores_300.pkl', 'xf_scores_300_rest.pkl'):
    try: X.update({r['qk']: r for r in pickle.load(open(W + f, 'rb'))['rows']})
    except FileNotFoundError: pass
def zs(v):
    v = np.asarray(v, float); m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s, nan=-9) if s > 0 else np.zeros(len(v))
def score(a, b, which):
    if which == 'san': return zs(list(a['san']) + list(b['san']))
    ks = [k for k in NN if np.isfinite(np.asarray(a[k], float)).any() and np.isfinite(np.asarray(b[k], float)).any()]
    return sum(WT[k] * zs(list(a[k]) + list(b[k])) for k in ks) / sum(WT[k] for k in ks)
rng = np.random.default_rng(0)
def one(qk, which, perm=False):
    a, b = S[qk], X[qk]; ns, no = len(a['keys']), len(b['keys'])
    sc = score(a, b, which); lab = np.r_[np.zeros(ns, bool), np.ones(no, bool)]
    if perm: lab = rng.permutation(lab)
    ws = q.loc[qk, 'pool'] / ns; wo = st[qk]['n_other'] / no
    same, oth = sc[~lab], sc[lab]
    fw = (oth > same.max()).sum() * wo >= 1
    t = a['keys'].index(qk) if qk in a['keys'] else None
    if t is None or perm: return dict(fw=fw)
    ts = sc[t]
    es, eo = (same > ts).sum() * ws, (oth > ts).sum() * wo
    return dict(fw=fw, lock=1 + es, open=1 + es + eo, eo=eo)
out = {}
keys = sorted(set(S) & set(X) & set(q.index))
for which in ('neural', 'san'):
    R = {k: one(k, which) for k in keys}
    T = {k: v for k, v in R.items() if 'lock' in v}
    rr = lambda r: 1 / r if r <= 25 else 0.
    lock = np.array([rr(v['lock']) for v in T.values()]); opn = np.array([rr(v['open']) for v in T.values()])
    P = [np.mean([one(k, which, True)['fw'] for k in keys]) for _ in range(50)]
    h = np.array([int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 for k in T])
    out[which] = dict(queries=len(keys), truth_sampled=len(T),
        formula_wrong_share=round(float(np.mean([v['fw'] for v in R.values()])), 3),
        formula_wrong_share_permuted=round(float(np.mean(P)), 3),
        formula_wrong_halves=[round(float(np.mean([R[k]['fw'] for k in keys if int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 == x])), 3) for x in (0, 1)],
        mrr_lock=round(float(lock.mean()), 4), mrr_open=round(float(opn.mean()), 4),
        top25_lock=round(float(np.mean([v['lock'] <= 25 for v in T.values()])), 3),
        top25_open=round(float(np.mean([v['open'] <= 25 for v in T.values()])), 3),
        top1_lock=round(float(np.mean([v['lock'] < 2 for v in T.values()])), 3),
        top1_open=round(float(np.mean([v['open'] < 2 for v in T.values()])), 3),
        median_other_above_truth=round(float(np.median([v['eo'] for v in T.values()])), 1),
        loss_from_other_formulas=round(float((lock - opn).sum()), 2),
        loss_halves=[round(float((lock - opn)[h == x].sum()), 2) for x in (0, 1)])
    print(which, json.dumps(out[which]))
json.dump(out, open('research/r1212/xf_bench.json', 'w'), indent=1)
