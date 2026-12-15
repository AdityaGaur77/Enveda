"""Can a better reranker promote ranks 2-5 to rank 1? Honest out-of-fold test on the 2,932-molecule bench.

The whole remaining headroom is reranking: on the hard bench the truth is inside the top 25 for 97.6 % of molecules
but at rank 1 for only 54.9 %. Promoting the ones at ranks 2-5 is worth ~+0.038 on the LB. This asks whether the
already-exported candidate features support that, using GroupKFold by molecule so no molecule is seen in training.

Protocol: LightGBM lambdarank, 5 folds grouped by `mid`, label = is_truth (exactly one per molecule). Scored as
MRR@25 / top-1, i.e. the competition metric on this bench. Compared against (a) the rr8 score alone, (b) the
deployed fused ensemble rank from baseline_ranks.parquet.
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

BENCH = r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard.parquet'
RANKS = r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet'

b = pd.read_parquet(BENCH)
rk = pd.read_parquet(RANKS)[['mid', 'truth_in_cap', 'rr8_fused_ens', 'truth_win_rank', 'n_same_formula',
                             'stratum']]
b = b.merge(rk, on='mid', how='left')

DROP = {'mid', 'pid', 'is_truth', 'key', 'smiles', 'formula', 'stratum_y', 'stratum_x'}
SCORES = {'rr8', 'nn', 'nn_pop', 'eng', 'pop', 'frag_def', 'frag_base', 'nn_ctrl', 'nn_ens'}
raw = [c for c in b.columns if c not in DROP and c not in SCORES and 'DIAG' not in c.upper()
       and b[c].dtype.kind in 'fib']
print('molecules', b.mid.nunique(), 'rows', len(b), '| raw features', len(raw))


def score(df, col, truth_col='is_truth', cap=None):
    d = df.dropna(subset=[col])
    if cap is not None:
        d = d[d.mid.isin(cap)]
    out = []
    for mid, g in d.groupby('mid', sort=False):
        o = g.sort_values(col, ascending=False)
        r = np.flatnonzero(o[truth_col].values == 1)
        out.append(1.0 / (r[0] + 1) if len(r) and r[0] < 25 else 0.0)
    out = np.array(out)
    return dict(n=len(out), top1=float((out == 1.0).mean()), top5=float((out >= 0.2).mean()),
                recall25=float((out > 0).mean()), mrr=float(out.mean()))


cap = set(rk[rk.truth_in_cap == True].mid)
for col in ('rr8', 'nn', 'eng', 'pop', 'frag_def'):
    if col in b:
        print('%-12s %s' % (col, score(b, col, cap=cap)))
# the deployed fused list is already a ranking: its stored rank IS the position
d = rk.dropna(subset=['rr8_fused_ens'])
r = pd.to_numeric(d.rr8_fused_ens, errors='coerce').values
print('%-12s %s' % ('fused_deployed', dict(n=len(r), top1=float((r == 1).mean()),
                                          top5=float((r <= 5).mean()), recall25=float((r <= 25).mean()),
                                          mrr=float(np.where(r <= 25, 1.0 / r, 0.0).mean()))))

# ---- out-of-fold LightGBM lambdarank on the raw candidate features
g = b.groupby('mid', sort=False)
order = np.concatenate([idx.index.values for _, idx in g])
b = b.loc[order].reset_index(drop=True)
sizes = g.size().values
X = b[raw].astype(np.float32).values
y = b.is_truth.values.astype(np.int8)
groups = b.mid.values

oof = np.zeros(len(b))
gkf = GroupKFold(n_splits=5)
for k, (tr, va) in enumerate(gkf.split(X, y, groups)):
    gtr = b.iloc[tr].groupby('mid', sort=False).size().values
    gva = b.iloc[va].groupby('mid', sort=False).size().values
    m = lgb.LGBMRanker(objective='lambdarank', n_estimators=400, learning_rate=0.05, num_leaves=31,
                       min_child_samples=40, subsample=0.8, colsample_bytree=0.8, random_state=0,
                       label_gain=[0, 1], verbose=-1)
    m.fit(X[tr], y[tr], group=gtr, eval_group=[gva], eval_set=[(X[va], y[va])],
          eval_at=[1, 25], callbacks=[lgb.early_stopping(50, verbose=False)])
    oof[va] = m.predict(X[va])
    print('fold %d best_iter %s' % (k, getattr(m, 'best_iteration_', '?')), flush=True)

b['oof'] = oof
print('\n%-12s %s' % ('lgbm_raw', score(b, 'oof', cap=cap)))
# blend with the deployed rr8 score (rank-free: standardise per molecule then add)
z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
b['_rz'] = b.groupby('mid').rr8.transform(z).fillna(0.0)
b['_oz'] = b.groupby('mid').oof.transform(z).fillna(0.0)
for w in (0.1, 0.2, 0.3, 0.5):
    b['_bl'] = b._rz + w * b._oz
    print('rr8 + %.1f*lgbm  %s' % (w, score(b, '_bl', cap=cap)))
