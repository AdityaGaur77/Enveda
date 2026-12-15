"""AN_COLS step 3: one frozen fusion test for the passing column (e1_pop / POOL_POP).

Frozen rule (prereg): inside same-formula groups of the shipped top-25,
z(1/(3+final_rank)) + 1.0 * z(pop), gl_fuse.rerank_multi semantics.
Test half = md5(mid) parity 1. Exact tie-averaged MRR@25, paired 10k bootstrap.
"""
import hashlib
import numpy as np, pandas as pd

R = 'work'
OUT = 'analysis/deepseek/work'
RNG = np.random.default_rng(0)
KRR = 3.0
LAM = 1.0


def half(mid):
    return int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2


def zscore(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros(len(v))
    mu, sd = v[ok].mean(), v[ok].std()
    if sd < 1e-12:
        return np.zeros(len(v))
    return np.where(ok, (v - mu) / sd, 0.0)


def rerank_multi(smis, base, formulas, coldict, lam, top_n=25, min_covered=2):
    n = len(smis)
    order = list(range(n))
    if n == 0:
        return order
    m = min(top_n, n)
    groups = {}
    for i in range(m):
        groups.setdefault(formulas[i], []).append(i)
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        v = np.array([coldict.get(smis[i], np.nan) for i in idx], float)
        c = int(np.isfinite(v).sum())
        if c < max(2, min_covered):
            continue
        fused = zscore([base[i] for i in idx]) + lam * zscore(v)
        fused = np.round(fused, 9)
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return order


def tie_rank(scores, truth_idx):
    s = np.round(np.asarray(scores, float), 9)
    t = s[truth_idx]
    greater = int((s > t).sum())
    eq = int((s == t).sum()) - 1
    return 1.0 + greater + 0.5 * eq


rks = []
for k in range(3):
    d = pd.read_parquet(f'{R}/out_v69-fair{k}/rank_rows.parquet')
    d['shard'] = k
    rks.append(d)
rk = pd.concat(rks, ignore_index=True)

e1s = []
for k in range(3):
    d = pd.read_parquet(f'{R}/out_v69-fair{k}/eng1_rows.parquet')
    d['shard'] = k
    e1s.append(d)
e1 = pd.concat(e1s, ignore_index=True).drop_duplicates(['mid', 'key'], keep='first')
POP = {(m, k): (float(p) if p == p else np.nan)
       for m, k, p in zip(e1.mid, e1.key, e1['pop'])}

def tie_rank_in_groups(g, base, cold, lam, truth_smi):
    """tie-averaged rank of truth_smi after same-formula reorder (gl_fuse semantics)."""
    n = len(g)
    groups = {}
    for i in range(n):
        groups.setdefault(g.formula.iloc[i], []).append(i)
    rank = None
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        v = np.array([cold.get(g.smiles.iloc[i], np.nan) for i in idx], float)
        c = int(np.isfinite(v).sum())
        if c < 2:
            continue
        fused = np.round(zscore([base[i] for i in idx]) + lam * zscore(v), 9)
        smis = [g.smiles.iloc[i] for i in idx]
        if truth_smi in smis:
            j = smis.index(truth_smi)
            t = fused[j]
            rank = float(idx[0]) + 1.0 + float((fused > t).sum()) + 0.5 * float((fused == t).sum() - 1)
    if rank is None:
        rank = float(g.final_rank.values[list(g.smiles).index(truth_smi)])
    return rank


rows = []
for mid, g in rk.groupby('mid'):
    g = g[g.final_rank <= 25].sort_values('final_rank').reset_index(drop=True)
    if g.empty or not (g.is_truth == 1).any():
        continue
    base = [1.0 / (KRR + r) for r in g.final_rank.values]
    cold = {}
    for s, k in zip(g.smiles, g.key):
        cold[s] = POP.get((mid, k), np.nan)
    ti = int(np.where(g.is_truth.values == 1)[0][0])
    tsmi = g.smiles.iloc[ti]
    r_base = float(g.final_rank.values[ti])
    r_new = tie_rank_in_groups(g, base, cold, LAM, tsmi)
    rows.append(dict(mid=mid, half=half(mid), base_rank=r_base, new_rank=r_new,
                     mrr_base=1.0 / r_base if r_base <= 25 else 0.0,
                     mrr_new=1.0 / r_new if r_new <= 25 else 0.0,
                     covered=int(np.isfinite([cold[s] for s in g.smiles]).sum()),
                     n=len(g)))
R = pd.DataFrame(rows)
R['d'] = R.mrr_new - R.mrr_base
test = R[R.half == 1]
fit = R[R.half == 0]
print('molecules', len(R), 'fit', len(fit), 'test', len(test))


def ci(d, n=10000):
    d = np.asarray(d, float)
    idx = RNG.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wl(df):
    w = int(((df.base_rank > 1) & (df.new_rank == 1)).sum())
    l = int(((df.base_rank == 1) & (df.new_rank > 1)).sum())
    return w, l


for name, df in [('fit', fit), ('test', test), ('all', R)]:
    w, l = wl(df)
    lo, hi = ci(df.d.values)
    print(f'{name}: n={len(df)} base {df.mrr_base.mean():.4f} -> new {df.mrr_new.mean():.4f} '
          f'dMRR {df.d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] W/L {w}/{l} '
          f'| covered>=2 {int((df.covered >= 2).sum())}/{len(df)}')

# rank-1 accuracy
for name, df in [('fit', fit), ('test', test)]:
    print(name, 'top1 base', round((df.base_rank == 1).mean(), 4), '-> new', round((df.new_rank <= 1.5).mean(), 4))
R.to_csv(f'{OUT}/an_cols_fuse_e1pop.csv', index=False)
print('saved', f'{OUT}/an_cols_fuse_e1pop.csv')
