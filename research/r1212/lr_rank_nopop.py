"""Learned ranker vs fixed fusion (MS-AGG idea) on leak-free NON-example lists.
Lists: r5 clean (116; 300 or 1000 deep) + r8 timsTOF (104; leaky for cp/v11/san -> reported apart).
Whole sampled list (not top 25), truth must be in the sample. Features per candidate (all within-list):
z and rank-percentile of v10, v9, cp, v11, san, pop; missing model -> 0 + a 'has' flag.
Models: FIXED = .48 v10 + .22 v9 + .16 cp + .14 v11 (+ 0.25 pop), LGBM lambdarank, logistic pairwise-free (pointwise LR).
CV: 5 folds by md5(qk); repeated with 5 different fold salts. Control: the same LGBM trained with shuffled truth labels.
Metric: MRR@25 and top-1 over lists where the truth is in the sample. Out: research/r1212/lr_rank_nopop.json"""
import json, pickle, hashlib, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
W = 'analysis/deepseek/work/'
M = ('v10', 'v9', 'cp', 'v11', 'san')
clean = set(pd.read_parquet(W + 'r5_clean150.parquet').key)
R = {r['qk']: ('r5', r) for r in pickle.load(open(W + 'r5_scores_300.pkl', 'rb'))['rows'] if r['qk'] in clean}
R.update({r['qk']: ('r5', r) for r in pickle.load(open(W + 'r5_scores_1000.pkl', 'rb'))['rows'] if r['qk'] in clean})
R.update({r['qk']: ('r8', r) for r in pickle.load(open(W + 'r8_tims_scores_300.pkl', 'rb'))['rows']})
pop = {}
for f, kc in (('r5_pool_cands2_all.parquet', 'skey'), ('r5_pool_cands_tims.parquet', 'ck')):
    p = pd.read_parquet(W + f, columns=['qk', kc, 'pop']); pop.update({(a, b): c for a, b, c in zip(p.qk, p[kc], p['pop'])})
def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2 or np.nanstd(v) == 0: return np.zeros(len(v)), 0.
    return np.where(ok, (v - np.nanmean(v)) / np.nanstd(v), 0.), 1.
def pr(v):
    v = np.nan_to_num(np.asarray(v, float), nan=-1e9); return pd.Series(v).rank(pct=True).values
rows = []
for qk, (b, r) in R.items():
    if qk not in r['keys'] or len(r['keys']) < 3: continue
    n = len(r['keys']); F = {}
    pv = np.array([pop.get((qk, k), np.nan) for k in r['keys']], float); pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0)
    for m, v in [(m, r[m]) for m in M] + [('pop', pv)]:
        F['z_' + m], F['has_' + m] = z(v); F['p_' + m] = pr(v)
    d = pd.DataFrame({k: (np.full(n, v) if np.isscalar(v) else v) for k, v in F.items()})
    d['qk'], d['bench'], d['y'] = qk, b, [int(k == qk) for k in r['keys']]
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
FE = [c for c in D.columns if c.startswith(('z_', 'p_', 'has_')) and not c.endswith('pop')]
def fixed(d, lam):
    w = dict(v10=.48, v9=.22, cp=.16, v11=.14); s = sum(w[m] * d['z_' + m] for m in w) / sum(w[m] * d['has_' + m].iloc[0] for m in w if d['has_' + m].iloc[0]) if any(d['has_' + m].iloc[0] for m in w) else 0 * d.z_v10
    return s + lam * d.z_pop
def evalq(d, s):
    s = np.asarray(s, float); t = s[d.y.values == 1][0]; r = 1 + (s > t).sum() + 0.5 * (s == t).sum() - 0.5
    return (1 / r if r <= 25 else 0.), float(r < 1.5)
Q = D.qk.unique()
res = {}
def run(salt, shuffle=False):
    fold = {q: int(hashlib.md5((salt + q).encode()).hexdigest(), 16) % 5 for q in Q}
    D['fold'] = D.qk.map(fold); out = {}
    for f in range(5):
        tr, te = D[D.fold != f].copy(), D[D.fold == f]
        if shuffle: tr['y'] = tr.groupby('qk').y.transform(lambda y: np.random.default_rng(f).permutation(y.values))
        tr = tr.sort_values('qk'); g = tr.groupby('qk', sort=False).size().values
        mdl = lgb.LGBMRanker(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, lambdarank_truncation_level=25, verbose=-1, random_state=0)
        mdl.fit(tr[FE], tr.y, group=g)
        lr = LogisticRegression(C=0.1, max_iter=2000, class_weight='balanced').fit(tr[FE], tr.y)
        for q, d in te.groupby('qk'):
            out.setdefault(q, {})
            out[q]['lgbm'] = evalq(d, mdl.predict(d[FE]))
            out[q]['logreg'] = evalq(d, lr.decision_function(d[FE]))
            out[q]['fixed'] = evalq(d, fixed(d, 0.0)); out[q]['fixed+pop.25'] = evalq(d, fixed(d, 0.25))
            out[q]['san'] = evalq(d, d.z_san)
    return out
B = D.groupby('qk').bench.first()
summary = {}
for salt in ('a', 'b', 'c', 'd', 'e'):
    o = run(salt)
    for meth in ('fixed', 'fixed+pop.25', 'san', 'lgbm', 'logreg'):
        for bench in ('r5', 'r8', 'all'):
            qs = [q for q in o if bench == 'all' or B[q] == bench]
            summary.setdefault((meth, bench), []).append((np.mean([o[q][meth][0] for q in qs]), np.mean([o[q][meth][1] for q in qs]), len(qs)))
o = run('a', shuffle=True)
for bench in ('r5', 'r8', 'all'):
    qs = [q for q in o if bench == 'all' or B[q] == bench]
    summary[('lgbm SHUFFLED labels', bench)] = [(np.mean([o[q]['lgbm'][0] for q in qs]), np.mean([o[q]['lgbm'][1] for q in qs]), len(qs))]
out = {}
for (meth, bench), v in sorted(summary.items(), key=lambda t: (t[0][1], t[0][0])):
    v = np.array(v); out[f'{bench} | {meth}'] = dict(mrr=round(v[:, 0].mean(), 4), mrr_sd_over_salts=round(v[:, 0].std(), 4), top1=round(v[:, 1].mean(), 3), n=int(v[0, 2]))
    print(f'{bench:4s} {meth:22s} MRR {v[:,0].mean():.4f} (sd {v[:,0].std():.4f})  top1 {v[:,1].mean():.3f}  n {int(v[0,2])}')
json.dump(out, open('research/r1212/lr_rank_nopop.json', 'w'), indent=1)
