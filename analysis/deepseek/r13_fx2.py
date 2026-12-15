"""R13_FX step 3 exploration v2: rank-1<->rank-2 swap rule family on the v69 bench.
Fire = all voters z-prefer the RANK-2 member over the leader. Compare with the c2-style
max-margin challenger pick. Also fire anatomy of the false (bucket-a) fires."""
import pickle, hashlib
from pathlib import Path
import numpy as np, pandas as pd

W = Path('analysis/deepseek/work')
ROOT = Path('.')
c = pd.read_parquet(W / 'web1208_v69_cands.parquet')
S = {x['qk']: x for x in pickle.load(open(W / 'web1208_v69_scores.pkl', 'rb'))['rows']}
SP = pd.read_parquet(W / 'web1208_np_spectra.parquet')
rk = pd.concat([pd.read_parquet(ROOT / f'work/out_v69-fair{k}/rank_rows.parquet').assign(shard=k) for k in range(3)])
libmax = rk.groupby(rk.key.astype(str)).lib_max.max().to_dict()
icecov = rk.groupby(rk.key.astype(str)).ice.apply(lambda s: bool(s.notna().any())).to_dict()
glcov = rk.groupby(rk.key.astype(str)).gl.apply(lambda s: bool(s.notna().any())).to_dict()

def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    v = np.where(ok, v, np.nanmean(v) if ok.any() else 0.0); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0

SC = ('v10', 'v9', 'cp', 'v11', 'san')
rows = []
for qk, g in c.groupby('qk'):
    g = g.sort_values('final_rank')
    L = list(g.smiles); keys = list(g.skey)
    trank = int(g[g.is_truth == 1].final_rank.iloc[0]) if g.is_truth.any() else 0
    x = S[qk]; pos = {str(s_): i for i, s_ in enumerate(x['smiles'])}
    try:
        o = [pos[s_] for s_ in L]
    except KeyError:
        continue
    Zs = {a: z(np.asarray(x[a], float)[o]) for a in SC}
    # rank-2 margin: z(rank2) - z(rank1) per scorer
    m = {a: float(Zs[a][1] - Zs[a][0]) for a in SC}
    # c2-style: max-min-margin same-formula different-key challenger
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as rmd
    fm = {}
    for s_ in L[:25]:
        mm = Chem.MolFromSmiles(s_)
        fm[s_] = rmd.CalcMolFormula(mm) if mm is not None else None
    lf = fm[L[0]]
    best = None
    for i in range(1, len(L)):
        if fm.get(L[i]) and lf and fm[L[i]] == lf and keys[i] != keys[0]:
            mv = min(float(Zs[a][i] - Zs[a][0]) for a in SC[:4])
            if best is None or mv > best[1]:
                best = (i, mv)
    sp = SP[SP.key == qk]
    pols = set(sp.pol)
    ads = list(sp.adduct)
    rows.append(dict(qk=qk, trank=trank, lib=float(libmax.get(qk, np.nan)), n_spec=len(sp),
                     pol='both' if pols == {'positive', 'negative'} else ('pos' if 'positive' in pols else 'neg'),
                     prim_ad=ads[int(np.argmax(np.asarray(sp.n_peaks)))], has_mh=int('[M+H]+' in ads),
                     ice_cov=bool(icecov.get(qk, False)), gl_cov=bool(glcov.get(qk, False)),
                     m4=float(min(m[a] for a in SC[:4])), m5=float(min(m[a] for a in SC)),
                     sv=int(sum(m[a] > 0 for a in SC[:4])), sv5=int(sum(m[a] > 0 for a in SC)),
                     c2_j=(best[0] if best else -1), c2_m=(best[1] if best else np.nan),
                     r2_sf=bool(len(L) > 1 and fm.get(L[1]) and lf and fm[L[1]] == lf)))

D = pd.DataFrame(rows)
D['bucket'] = np.where(D.trank == 1, 'a', np.where(D.trank <= 5, 'b', np.where(D.trank <= 25, 'c', 'd')))
D['half'] = ['fit' if int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 == 0 else 'test' for k in D.qk]
D.to_parquet(W / 'r13_fires.parquet')

def mrr(tranks):
    t = np.asarray(tranks, float)
    return np.where(t >= 1, 1 / np.where(t >= 1, t, 1), 0.0)

def price(D, fire, swap_with=2, label=''):
    """fire: boolean Series. Swap leader with rank `swap_with` member on fired lists."""
    f = D[fire]
    before = mrr(D.trank).sum()
    tr = D.trank.values.astype(float).copy()
    tr[fire.values] = np.where(D.trank[fire].values == swap_with, 1.0,
                        np.where(D.trank[fire].values == 1, 2.0, D.trank[fire].values))
    after = mrr(tr).sum()
    resc = int(((f.bucket == 'b') & (f.trank == swap_with)).sum())
    deeper = int(((f.bucket != 'a') & (f.trank != swap_with)).sum())
    brk = int((f.bucket == 'a').sum())
    print(f'{label:38s} fires {len(f):3d}  fix(rescue r2) {resc:3d}  break(a) {brk:3d}  other {deeper:3d}  '
          f'dMRR all {(after - before) / len(D):+.4f}  fit {(mrr(tr[D.half == "fit"]).sum() - mrr(D.trank[D.half == "fit"]).sum()) / (D.half == "fit").sum():+.4f}  '
          f'test {(mrr(tr[D.half == "test"]).sum() - mrr(D.trank[D.half == "test"]).sum()) / (D.half == "test").sum():+.4f}')
    return after - before

base = mrr(D.trank).sum() / len(D)
print(f'base MRR {base:.4f}  n {len(D)}  rank2-is-same-formula-as-leader: {D.r2_sf.mean():.2f}')
print(f'ICE covered (sim): {D.ice_cov.mean():.2f}   GL covered: {D.gl_cov.mean():.2f}')

print('\n== c2-style baseline (max-min-margin challenger, any rank) ==')
fire_c2 = (D.c2_m > 0)
f = D[fire_c2]
resc_c2 = int(((f.bucket == 'b') & (f.trank == f.c2_j + 1)).sum())
tr = D.trank.values.astype(float).copy()
for i in np.where(fire_c2)[0]:
    j = D.c2_j.iloc[i]
    if D.trank.iloc[i] == j + 1: tr[i] = 1.0
    elif D.trank.iloc[i] == 1: tr[i] = 2.0
print(f'c2 pick (4v, margin>0)           fires {fire_c2.sum():3d}  rescue {resc_c2:3d}  break {int((f.bucket == "a").sum()):3d}  dMRR {(mrr(tr).sum() - mrr(D.trank).sum()) / len(D):+.4f}')

print('\n== rank-2 swap family ==')
price(D, D.m4 > 0, 2, 'A all4 prefer r2 (m>0)')
price(D, D.m5 > 0, 2, 'B all5 (incl san)')
price(D, (D.m4 > 0) & (D.lib < 0.825), 2, 'A + lib<0.825')
price(D, (D.m5 > 0) & (D.lib < 0.825), 2, 'B + lib<0.825')
price(D, (D.m4 > 0) & (~D.ice_cov), 2, 'A + ICE-blind(sim)')
price(D, (D.m5 > 0) & (~D.ice_cov), 2, 'B + ICE-blind(sim)')
price(D, (D.m5 > 0) & (~D.ice_cov) & (D.lib < 0.825), 2, 'B + ICE-blind + lib guard')
for th in (0.1, 0.25, 0.5):
    price(D, (D.m4 > th) & (D.lib < 0.825), 2, f'A m>{th} + lib guard')
    price(D, (D.m5 > th) & (D.lib < 0.825), 2, f'B m>{th} + lib guard')

print('\n== false-fire anatomy: A-fires on bucket a ==')
fa = D[(D.m4 > 0) & (D.bucket == 'a')]
print(fa[['qk', 'lib', 'pol', 'prim_ad', 'n_spec', 'ice_cov', 'm4', 'm5', 'sv']].to_string(index=False))
print('\n== A-fires on bucket b (fix when trank==2) ==')
fb = D[(D.m4 > 0) & (D.bucket == 'b')].copy()
fb['rescue'] = fb.trank == 2
print(fb[['qk', 'trank', 'rescue', 'lib', 'pol', 'prim_ad', 'n_spec', 'ice_cov', 'm4', 'm5']].sort_values('rescue').to_string(index=False))
print('\nrescue vs break feature medians (A fires):')
print(D[(D.m4 > 0)].groupby(D[(D.m4 > 0)].trank == 2)[['lib', 'n_spec', 'm4', 'm5', 'sv']].median().to_string())
print('\nA-fire counts by pol x prim_ad x outcome:')
ff = D[D.m4 > 0].copy(); ff['out'] = np.where(ff.trank == 2, 'rescue', np.where(ff.trank == 1, 'break', 'other'))
print(pd.crosstab([ff.pol, ff.prim_ad], ff.out).to_string())
print('\nice_cov on A-fires:', ff.ice_cov.value_counts().to_dict())
print('A-fires lib>=0.825:', int((ff.lib >= 0.825).sum()), 'of', len(ff))
