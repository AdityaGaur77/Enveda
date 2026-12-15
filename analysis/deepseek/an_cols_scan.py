"""AN_COLS step 2: preregistered pair scan of unused per-candidate columns.

Protocol: analysis/deepseek/work/an_cols_prereg.md
"""
import hashlib, json
import numpy as np, pandas as pd
import lightgbm as lgb

R = 'work'
OUT = 'analysis/deepseek/work'
rng0 = np.random.default_rng(0)


def half(mid):
    return int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2  # 0 = fit


# ---------- loads ----------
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
e1 = pd.concat(e1s, ignore_index=True)
e1 = e1.drop_duplicates(['mid', 'key'], keep='first')
e1idx = e1.set_index(['mid', 'key'])
FCOLS = [c for c in e1.columns if c.startswith('f_')]

nrk = json.load(open(f'{R}/newranker/newranker_npfree.json'))
gains = []
for s in nrk['boosters']:
    b = lgb.Booster(model_str=s)
    gains.append(b.feature_importance('gain'))
G = np.mean(gains, axis=0)
ZGF = [f'f_{f}' for f, g in zip(nrk['features'], G) if g == 0]
nun = e1[FCOLS].nunique(dropna=False)
CONST = set(nun[nun <= 1].index)

# ---------- pairs ----------
iso = pd.read_csv(f'{OUT}/iso75_final.csv')
hard_mids = set(iso.mid.astype(str))

pair_rows = []
for mid, g in rk.groupby('mid'):
    tr = g[g.is_truth == 1].sort_values('final_rank')
    r1 = g[g.final_rank == 1]
    r2 = g[g.final_rank == 2]
    if tr.empty or r1.empty:
        continue
    trank = int(tr.final_rank.iloc[0])
    trow = tr.iloc[0]
    if mid in hard_mids:
        if trank <= 1:
            continue
        kind, imp = 'hard', r1.iloc[0]
    else:
        if trank != 1 or r2.empty:
            continue
        kind, imp = 'correct', r2.iloc[0]
    pair_rows.append(dict(mid=mid, kind=kind, t_key=trow.key, i_key=imp.key,
                          t_rank=trank, i_rank=int(imp.final_rank),
                          pc_t=trow.pc_rank, pc_i=imp.pc_rank,
                          lm_t=trow.lib_max, lm_i=imp.lib_max,
                          pop_t=trow['pop'], pop_i=imp['pop'],
                          v_t=trow.v_rank, v_i=imp.v_rank, e_t=trow.e_rank, e_i=imp.e_rank,
                          sf_t=trow.fused_rank, sf_i=imp.fused_rank))
pairs = pd.DataFrame(pair_rows)
pairs['half'] = pairs.mid.map(half)
print('pairs', pairs.kind.value_counts().to_dict())
print('half x kind', {str(k): int(v) for k, v in pairs.groupby(['half', 'kind']).size().items()})

_mi = list(zip(pairs.mid, pairs.t_key))
_ii = list(zip(pairs.mid, pairs.i_key))
_e = e1idx.reindex(pd.MultiIndex.from_tuples(_mi))[FCOLS].values
_ei = e1idx.reindex(pd.MultiIndex.from_tuples(_ii))[FCOLS].values
EPOS = {c: j for j, c in enumerate(FCOLS)}


def spec_values(col):
    if col == 'pc_rank':
        return pairs.pc_t.values.astype(float), pairs.pc_i.values.astype(float)
    if col == 'lib_max':
        return pairs.lm_t.values.astype(float), pairs.lm_i.values.astype(float)
    if col == 'pop':
        return pairs.pop_t.values.astype(float), pairs.pop_i.values.astype(float)
    if col == 'v_rank':
        return pairs.v_t.values.astype(float), pairs.v_i.values.astype(float)
    if col == 'e_rank':
        return pairs.e_t.values.astype(float), pairs.e_i.values.astype(float)
    if col == 'fused_rank':
        return pairs.sf_t.values.astype(float), pairs.sf_i.values.astype(float)
    if col == 'old_score':
        return _e[:, EPOS['old_score']] if False else (
            e1idx.reindex(pd.MultiIndex.from_tuples(_mi))['old_score'].values,
            e1idx.reindex(pd.MultiIndex.from_tuples(_ii))['old_score'].values)
    if col == 'old_rank':
        return (e1idx.reindex(pd.MultiIndex.from_tuples(_mi))['old_rank'].values,
                e1idx.reindex(pd.MultiIndex.from_tuples(_ii))['old_rank'].values)
    if col == 'e1_pop':
        return (e1idx.reindex(pd.MultiIndex.from_tuples(_mi))['pop'].values,
                e1idx.reindex(pd.MultiIndex.from_tuples(_ii))['pop'].values)
    j = EPOS[col]
    return _e[:, j], _ei[:, j]


def acc(v, n=None):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, 0
    return float(np.mean(v > 0) + 0.5 * np.mean(v == 0)), len(v)


def boot(v, n=10000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return np.nan, np.nan
    idx = rng0.integers(0, len(v), (n, len(v)))
    a = np.where(v[idx] > 0, 1.0, np.where(v[idx] == 0, 0.5, 0.0)).mean(1)
    return tuple(np.percentile(a, [2.5, 97.5]))


rows = []
for col in ['pc_rank', 'lib_max', 'pop', 'old_score', 'old_rank', 'e1_pop', 'v_rank', 'e_rank', 'fused_rank'] + ZGF:
    t, i = spec_values(col)
    diff = np.asarray(t, float) - np.asarray(i, float)
    r = dict(col=col)
    for h in (0, 1):
        m = ((pairs.half == h) & (pairs.kind == 'hard')).values
        a, n = acc(diff[m])
        lo, hi = boot(diff[m])
        r[f'raw_h{h}'], r[f'n_h{h}'], r[f'lo_{h}'], r[f'hi_{h}'] = a, n, lo, hi
    r['sign'] = 1 if (r['raw_h0'] == r['raw_h0'] and r['raw_h0'] >= 0.5) else -1
    for h in (0, 1):
        m = ((pairs.half == h) & (pairs.kind == 'hard')).values
        d = r['sign'] * diff[m]
        a, n = acc(d)
        lo, hi = boot(d)
        r[f'acc_h{h}'], r[f'lo_{h}'], r[f'hi_{h}'] = a, lo, hi
    rows.append(r)

tab = pd.DataFrame(rows)

grows = []
REFS = ['v_rank', 'e_rank', 'fused_rank']
for col in ['pc_rank', 'lib_max', 'pop', 'old_score', 'old_rank', 'e1_pop'] + REFS + ZGF:
    t, i = spec_values(col)
    d = np.asarray(t, float) - np.asarray(i, float)  # rank1 - rank2
    g = dict(col=col)
    for h in (0, 1):
        m = ((pairs.half == h) & (pairs.kind == 'correct')).values
        x = d[m]
        x = x[np.isfinite(x)]
        s = tab.loc[tab.col == col, 'sign'].iloc[0]
        g[f'brk_h{h}'] = float(np.mean(s * x < 0) + 0.5 * np.mean(s * x == 0)) if len(x) else np.nan
        g[f'keep_h{h}'] = float(np.mean(s * x > 0) + 0.5 * np.mean(s * x == 0)) if len(x) else np.nan
        g[f'ncor_h{h}'] = len(x)
    grows.append(g)
tab = tab.merge(pd.DataFrame(grows), on='col', how='left')

tab['const'] = tab.col.isin(CONST)
tab['pass'] = ((tab.acc_h0 >= 0.62) & (tab.acc_h1 >= 0.62) &
               (tab.brk_h0 <= tab.acc_h0) & (tab.brk_h1 <= tab.acc_h1) & (~tab.const))
tab['pass_ci'] = ((tab.lo_0 >= 0.62) & (tab.lo_1 >= 0.62) & (~tab.const))

pd.set_option('display.width', 260)
cols = ['col', 'sign', 'n_h0', 'acc_h0', 'lo_0', 'hi_0', 'n_h1', 'acc_h1', 'lo_1', 'hi_1',
        'brk_h0', 'brk_h1', 'const', 'pass']
print(tab.sort_values('acc_h0', ascending=False)[cols].to_string(index=False))
tab.to_csv(f'{OUT}/an_cols_scan.csv', index=False)
print('\nsaved', f'{OUT}/an_cols_scan.csv')
print('PASSERS:', tab.loc[tab['pass'], 'col'].tolist())
