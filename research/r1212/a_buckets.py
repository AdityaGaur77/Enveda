"""A (r1212): where do misses come from on LEAK-FREE, NON-example molecules (r5 clean 116 of 150 (+24 deep), r8 timsTOF 104).
Lists are same-formula pools (PubChem +-10 ppm with the TRUE formula + v2 pool + COCONUT), so the formula is given by design.
Scored lists are a random md5 prefix (300; 1000 for 24 deep r5 queries) of the capped-2000 pool, so the truth is only sometimes in it.
Truth's pool-wide rank is estimated from q = share of scored non-truth candidates that beat it:
  est rank in the FULL same-formula window = 1 + q * (full - 1),
and each query is weighted 1 / P(truth in scored prefix) = capped / n_scored (inverse-probability weight).
Scorers: z-sum of the 4 V-models (r5: v10 .48 v9 .22 cp .16 v11 .14; r8 has cp+v11 only) and sanpier 'san' alone.
r8 'san' also has the exact rank in the capped 2000 pool (r9_san_tims.csv) as a check.
Out: research/r1212/a_buckets.json"""
import pickle, json, numpy as np, pandas as pd
W = 'analysis/deepseek/work/'
NN = ('v10', 'v9', 'cp', 'v11'); WT = dict(v10=.48, v9=.22, cp=.16, v11=.14)

def fz(v):
    v = np.asarray(v, float); m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else v * 0

def score(r, arm):
    if arm == 'san': return np.nan_to_num(np.asarray(r['san'], float), nan=-1e9)
    ks = [k for k in NN if np.isfinite(np.asarray(r[k], float)).any()]
    return sum(WT[k] * fz(r[k]) for k in ks)

def bucket(rank):
    return '1' if rank < 1.5 else '2-5' if rank <= 5 else '6-25' if rank <= 25 else '26-100' if rank <= 100 else '>100'

st5 = pd.DataFrame(json.load(open(W + 'r5_pool_stats.json'))).set_index('qk')
st8 = pd.DataFrame(json.load(open(W + 'r5_pool_stats_tims.json'))).set_index('qk')
clean = set(pd.read_parquet(W + 'r5_clean150.parquet').key)
r300 = {r['qk']: r for r in pickle.load(open(W + 'r5_scores_300.pkl', 'rb'))['rows']}
r1000 = {r['qk']: r for r in pickle.load(open(W + 'r5_scores_1000.pkl', 'rb'))['rows']}
r8 = {r['qk']: r for r in pickle.load(open(W + 'r8_tims_scores_300.pkl', 'rb'))['rows']}
san8 = pd.read_csv(W + 'r9_san_tims.csv').set_index('qk')

rows = []
for bench, R, st in (('r5', {**r300, **r1000}, st5), ('r8', r8, st8)):
    for qk, r in R.items():
        if bench == 'r5' and qk not in clean: continue
        s = st.loc[qk]; full, capped, n = int(s.full), int(s.capped), len(r['keys'])
        base = dict(bench=bench, qk=qk, full=full, capped=capped, n=n, truth_in_db=bool(s.truth_in),
                    other_formula_share=float(1 - s.n_pc_formula / max(s.n_pc, 1)))
        if not s.truth_in:
            rows.append({**base, 'w': 1.0, 'bucket_nn': 'no_db', 'bucket_san': 'no_db'}); continue
        if qk not in r['keys']:
            rows.append({**base, 'w': 0.0}); continue          # carried by the IPW weight of the present ones
        t = r['keys'].index(qk); d = {**base, 'w': capped / n}
        for arm in ('nn', 'san'):
            sc = score(r, arm); q = (np.delete(sc, t) > sc[t]).mean() if n > 1 else 0.
            d['rank_' + arm] = 1 + q * (full - 1); d['bucket_' + arm] = bucket(d['rank_' + arm]); d['q_' + arm] = q
        if bench == 'r8': d['san_rank_capped_exact'] = int(san8.loc[qk, 'san'])
        rows.append(d)
D = pd.DataFrame(rows)
order = ['1', '2-5', '6-25', '26-100', '>100', 'no_db']
out = {}
for bench in ('r5', 'r8', 'all'):
    x = D if bench == 'all' else D[D.bench == bench]
    nq = int(x.bench.size); nodb = int((~x.truth_in_db).sum())
    o = dict(queries=nq, no_db=nodb, truth_scored=int((x.w > 0).sum() - nodb))
    for arm in ('nn', 'san'):
        y = x[x.w > 0]; wsum = y.groupby('bucket_' + arm).w.sum()
        # scale the in-db weights so they sum to the in-db count, no_db keeps its count
        indb = y[y['bucket_' + arm] != 'no_db'].w.sum(); k = (nq - nodb) / indb if indb else 0
        o[arm] = {b: round(float(wsum.get(b, 0) * (1 if b == 'no_db' else k)) / nq, 3) for b in order}
        o[arm + '_raw_counts'] = {b: int((y['bucket_' + arm] == b).sum()) for b in order}
    out[bench] = o
if (D.bench == 'r8').any():
    z = D[(D.bench == 'r8')]
    out['r8_san_exact_capped2000'] = {b: int(c) for b, c in pd.cut(z.dropna(subset=['truth_in_db']).pipe(
        lambda t: pd.Series(san8.loc[t.qk, 'san'].values)), [0, 1, 5, 25, 100, 3000], labels=order[:5]).value_counts().items()}
    out['r8_full_window_median'] = int(z.full.median())
out['other_formula_share_median'] = {b: round(float(D[D.bench == b].other_formula_share.median()), 3) for b in ('r5', 'r8')}
D.to_csv('research/r1212/a_buckets_rows.csv', index=False)
json.dump(out, open('research/r1212/a_buckets.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
assert abs(sum(out['all']['nn'].values()) - 1) < 0.02, 'bucket shares must sum to 1'
