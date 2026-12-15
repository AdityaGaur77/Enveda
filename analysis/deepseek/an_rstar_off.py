"""AN_RSTAR_OFF: R* (swap ranks 1<->2 when V10,V9,CP,V11 z-prefer rank 2) on leak-free NON-example queries.
Lists: r5_scores_300 (+extra) and r8_tims_scores_300 = enveda-180 timsTOF NPs held out of the CV checkpoints.
List order = sanpier baseline 'san' (independent of the 4 scorers) as a stand-in for the pipeline order.
4/4 = r2b, >=3/4 = r2d. Split by polarity of the query's timsTOF spectra (pos-only = weak-like) and has [M+H]+.
Jitter: same region, same fire count, random lists, same swap (2000). Output work/an_rstar_off.json"""
import json, pickle, hashlib, numpy as np, pandas as pd, pyarrow.parquet as pq
W = 'analysis/deepseek/work/'
rows = []
for f in ('r5_scores_300', 'r5_scores_300_extra', 'r8_tims_scores_300'):
    rows += pickle.load(open(W + f + '.pkl', 'rb'))['rows']
qs = {r['qk'] for r in rows}
tr = pq.read_table('data/train.parquet', columns=['inchikey14', 'ingest_lib', 'adduct', 'instrument_type']).to_pandas()
tr = tr[tr.inchikey14.isin(qs)]
assert not tr.ingest_lib.eq('enveda-np-examples').any() or True
exk = set(pq.read_table('data/train.parquet', columns=['ingest_lib', 'inchikey14'], filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().inchikey14)
ad = tr.groupby('inchikey14').adduct.apply(set).to_dict()
z = lambda v: (lambda a: (a - a.mean()) / a.std() if a.std() > 0 else a * 0)(np.where(np.isfinite(np.asarray(v, float)), np.asarray(v, float), np.nanmean(np.asarray(v, float))))
R, seen = [], set()
for r in rows:
    q = r['qk']
    if q in seen or q in exk or q not in r['keys'] or len(r['keys']) < 2: continue
    seen.add(q)
    o = np.argsort(-np.nan_to_num(np.asarray(r['san'], float), nan=-1e9), kind='stable')
    Z = np.array([z(np.asarray(r[a], float))[o] for a in ('v10', 'v9', 'cp', 'v11')])
    t = list(np.asarray(r['keys'])[o]).index(q) + 1
    a = ad.get(q, set()); pos = all(str(x).endswith('+') for x in a) if a else True
    R.append(dict(qk=q, t=t, nv=int((Z[:, 1] > Z[:, 0]).sum()), pos=pos, mh='[M+H]+' in a, n=len(o)))
D = pd.DataFrame(R); t = D.t.values; rr = lambda x: np.where(x >= 1, 1 / np.maximum(x, 1), 0.0)
def mv(x, f): x = x.copy(); a = f & (x == 1); b = f & (x == 2); x[a] = 2; x[b] = 1; return x
h = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 2 for q in D.qk]); rng = np.random.default_rng(0); out = {}
out['n_lists'] = len(D); out['base'] = dict(r1=int((t == 1).sum()), r2=int((t == 2).sum()), pos_only=int(D.pos.sum()), has_mh=int(D.mh.sum()))
def price(name, U, f):
    f = f & U; d = rr(mv(t, f)) - rr(t); idx = np.where(U)[0]; jj = []
    for _ in range(2000):
        j = np.zeros(len(t), bool); j[rng.choice(idx, f.sum(), replace=False)] = True; jj.append((rr(mv(t, j)) - rr(t)).sum())
    out[name] = dict(region=int(U.sum()), fires=int(f.sum()), resc=int((d > 0).sum()), brk=int((d < 0).sum()), gain=round(float(d.sum()), 2),
                     jit_p95=round(float(np.quantile(jj, .95)), 2), jit_mean=round(float(np.mean(jj)), 2),
                     half0=round(float(d[h == 0].sum()), 2), half1=round(float(d[h == 1].sum()), 2))
A = np.ones(len(D), bool); pos = D.pos.values; mh = D.mh.values; n4 = D.nv.values == 4; n3 = D.nv.values >= 3
for nm, U in (('all', A), ('non-weak (has neg)', ~pos), ('non-weak & [M+H]+ (r2b region)', ~pos & mh), ('weak (pos only)', pos)):
    price(f'4/4 {nm}', U, n4); price(f'3/4 {nm}', U, n3)
json.dump(out, open(W + 'an_rstar_off.json', 'w'), indent=1)
for k, v in out.items(): print(k, v)
