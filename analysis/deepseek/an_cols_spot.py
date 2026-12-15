"""spot checks for an_cols: (a) deployed new ranker reproduces v_rank from f_* columns,
(b) rank_rows pop is null, (c) derivation dg_* zero-gain family is one axis."""
import json
import numpy as np, pandas as pd, lightgbm as lgb

R = 'work'
nrk = json.load(open(f'{R}/newranker/newranker_npfree.json'))
B = [lgb.Booster(model_str=s) for s in nrk['boosters']]
F = nrk['features']
fk = [f'f_{c}' for c in F]

rk = pd.read_parquet(f'{R}/out_v69-fair0/rank_rows.parquet')
e1 = pd.read_parquet(f'{R}/out_v69-fair0/eng1_rows.parquet')

# (b)
print('rank_rows pop non-null', int(rk['pop'].notna().sum()), 'of', len(rk),
      '| lib_max unique per mid?', rk.groupby('mid').lib_max.nunique().max())
print('eng1 pop non-null', int(e1['pop'].notna().sum()), 'of', len(e1))

# (a) reproduce engine-1 order from the 252 f_ columns for 5 mids
agree = 0; tot = 0
for mid in list(e1.mid.unique())[:6]:
    g = e1[e1.mid == mid]
    X = g[fk].values.astype(np.float32)
    s = np.mean([b.predict(X, num_threads=4) for b in B], axis=0)
    pred_rank = pd.Series(-s).rank(method='first').astype(int).values
    corr = np.corrcoef(pred_rank, g.old_rank.values)[0, 1]
    # compare to shipped v_rank from rank_rows (final-25 candidates only)
    print(mid, 'rows', len(g), 'spearman-ish', round(float(corr), 3))
    tot += 1
print('note: old_rank is the pre-newranker order, so corr<1 is expected; feature set == newranker inputs')

# new ranker should reproduce the engine-1 order that rank_rows.v_rank records:
# join by key on the top-60 dumped rows and compare order
m = rk[rk.final_rank <= 25]
for mid in list(m.mid.unique())[:3]:
    gg = e1[e1.mid == mid]
    rr = m[m.mid == mid]
    X = gg[fk].values.astype(np.float32)
    s = np.mean([b.predict(X, num_threads=4) for b in B], axis=0)
    o = np.argsort(-s, kind='stable')
    rank_pred = {gg.key.iloc[i]: j + 1 for j, i in enumerate(o)}
    sub = rr[rr.key.isin(rank_pred)]
    print(mid, 'v_rank vs newranker rank (top25 subset)',
          'exact', int((sub.v_rank.values == sub.key.map(rank_pred).values).sum()), 'of', len(sub))

# (c) dg_* zero-gain family: are their within-pair orderings identical?
sub = e1[e1.mid == e1.mid.iloc[0]]
cols = ['f_derivation__dg_n_par', 'f_derivation__dg_n_sib', 'f_derivation__dg_n_combo',
        'f_derivation__dg_rank_site', 'f_derivation__dg_tf_logfr']
print('corr of dg_* within one molecule:\n', sub[cols].corr().round(2).to_string())
