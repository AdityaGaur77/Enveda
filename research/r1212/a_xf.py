"""Cross-formula bench (r1212): how often does the +-10 ppm window's leader carry a WRONG formula? r5 clean (leak-free V-models).
Same-formula sample: r5_scores_300/1000 (random md5 prefix of the same-formula pool). Other-formula sample: xf_scores_300(+_rest)
(random <= 300 of the other-formula window rows, research/r1212/xf_pools.py). Scores are per-candidate, so both samples are
z-scored TOGETHER per model. Order = neural z-sum (.48/.22/.16/.14) + LAM * z(pop).
Each sampled row stands for N/n window rows (N = window count of its group, n = sampled). Full-window leader = the row where the
cumulative weight from the top first reaches 1; truth's full-window rank = 1 + sum of weights of rows above it.
Out: research/r1212/a_xf.json"""
import pickle, json, numpy as np, pandas as pd
W = 'analysis/deepseek/work/'
NN = ('v10', 'v9', 'cp', 'v11'); WT = dict(v10=.48, v9=.22, cp=.16, v11=.14)
clean = set(pd.read_parquet(W + 'r5_clean150.parquet').key)
same = {r['qk']: r for r in pickle.load(open(W + 'r5_scores_300.pkl', 'rb'))['rows'] if r['qk'] in clean}
same.update({r['qk']: r for r in pickle.load(open(W + 'r5_scores_1000.pkl', 'rb'))['rows'] if r['qk'] in clean})
oth = {r['qk']: r for r in pickle.load(open(W + 'xf_scores_300_rest.pkl', 'rb'))['rows']}
oth.update({r['qk']: r for r in pickle.load(open(W + 'xf_scores_300.pkl', 'rb'))['rows']})
st5 = pd.DataFrame(json.load(open(W + 'r5_pool_stats.json'))).set_index('qk')
xst = json.load(open(W + 'xf_stats.json'))
p1 = pd.read_parquet(W + 'r5_pool_cands2_all.parquet', columns=['qk', 'skey', 'pop'])
p2 = pd.read_parquet(W + 'xf_cands.parquet', columns=['qk', 'skey', 'pop', 'formula'])
POP = {(a, b): c for a, b, c in zip(p1.qk, p1.skey, p1['pop'])}; POP.update({(a, b): c for a, b, c in zip(p2.qk, p2.skey, p2['pop'])})
FOR = {(a, b): f for a, b, f in zip(p2.qk, p2.skey, p2.formula)}
def z(v):
    v = np.asarray(v, float); m, s = np.nanmean(v), np.nanstd(v); return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))
out = {}
for LAM in (0.0, 0.25, 0.5):
    rows = []
    for qk in sorted(set(same) & set(oth)):
        a, b = same[qk], oth[qk]
        if not len(b['keys']): continue
        Ns, Nn = int(st5.loc[qk, 'full']), int(xst[qk]['n_other'])
        keys = a['keys'] + b['keys']; grp = np.array([0] * len(a['keys']) + [1] * len(b['keys']))
        ks = [k for k in NN if np.isfinite(np.asarray(a[k] + b[k], float)).any()]
        sc = sum(WT[k] * z(a[k] + b[k]) for k in ks) / sum(WT[k] for k in ks)
        pv = np.array([POP.get((qk, k), np.nan) for k in keys], float); pv = np.where(np.isfinite(pv), pv, np.nanmin(pv))
        sc = sc + LAM * z(pv)
        w = np.where(grp == 0, Ns / len(a['keys']), Nn / len(b['keys']))
        o = np.argsort(-sc, kind='stable'); cw = np.cumsum(w[o])
        lead = o[np.searchsorted(cw, 1.0)] if cw[-1] >= 1 else o[0]
        r = dict(qk=qk, Ns=Ns, Nn=Nn, lead_other=bool(grp[lead] == 1), truth_in_sample=qk in a['keys'])
        top3 = o[:np.searchsorted(cw, 3.0) + 1]; r['top3_other_share'] = float(w[top3][grp[top3] == 1].sum() / w[top3].sum())
        if qk in a['keys']:
            t = a['keys'].index(qk)
            above = sc > sc[t]
            r['rank_all'] = 1 + float(w[above].sum()); r['rank_same'] = 1 + float(w[above & (grp == 0)].sum())
            r['above_other'] = float(w[above & (grp == 1)].sum())
        rows.append(r)
    D = pd.DataFrame(rows); T = D[D.truth_in_sample]
    def bucket(x): return '1' if x < 1.5 else '2-5' if x <= 5 else '6-25' if x <= 25 else '>25'
    res = dict(queries=len(D), lead_other_formula=round(float(D.lead_other.mean()), 3),
               top3_other_share_mean=round(float(D.top3_other_share.mean()), 3), truth_in_sample=len(T))
    if len(T):
        res['truth_rank_same_formula_only'] = T.rank_same.map(bucket).value_counts().to_dict()
        res['truth_rank_all_formulas'] = T.rank_all.map(bucket).value_counts().to_dict()
        miss = T[T.rank_all >= 1.5]
        res['missed'] = len(miss)
        res['missed_with_wrong_formula_leader'] = int(miss.lead_other.sum())
        res['missed_only_because_of_other_formulas'] = int(((miss.rank_same < 1.5)).sum())
        res['rank1_lost_to_other_formula_share'] = round(float((T.rank_same < 1.5).sum() and ((T.rank_same < 1.5) & (T.rank_all >= 1.5)).sum() / (T.rank_same < 1.5).sum()), 3)
    out[f'LAM={LAM}'] = res
json.dump(out, open('research/r1212/a_xf.json', 'w'), indent=1); print(json.dumps(out, indent=1))
