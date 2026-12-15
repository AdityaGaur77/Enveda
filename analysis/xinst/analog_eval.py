"""Step 4c: analog-parent retrieval metrics. Top-1 parent per unit by base modcos, power-transform modcos,
reliability-weighted modcos, and a LightGBM regressor of Tanimoto (trained on TRAIN units, early stop on DEV).
Metric: Tanimoto(top-1 parent, truth) on TEST (truth excluded from the library), paired bootstrap vs base.
Out: work/xinst/report_analog.json

py -3.11 -I -X utf8 analysis/xinst/analog_eval.py
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

W = 'C:/Users/adity/Downloads/Enveda/work/xinst'
RNG = np.random.default_rng(5)


def boot(a, b=None, n=2000):
    d = np.asarray(a, float) - (0 if b is None else np.asarray(b, float))
    m = d[RNG.integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(d.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


A = pd.read_parquet(f'{W}/analog_cands.parquet')
U = pd.read_parquet(f'{W}/units.parquet')
for c in ['mc', 'mcp', 'mcr']:
    A[f'r_{c}'] = A.groupby('uid')[c].rank(ascending=False)
    A[f'g_{c}'] = A[c] - A.groupby('uid')[c].transform('max')
A['adelta'] = A.delta.abs()
A['n_c'] = A.groupby('uid').mc.transform('size')
FE = ['mc', 'nm', 'mcp', 'mcr', 'nhit', 'delta', 'adelta', 'tims', 'r_mc', 'r_mcp', 'r_mcr', 'g_mc', 'g_mcp', 'g_mcr', 'n_c']
tr = A.split == 'train'; dv = A.split == 'dev'
bst = lgb.train(dict(objective='regression', learning_rate=0.03, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8,
                     bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=1),
                lgb.Dataset(A.loc[tr, FE], A.loc[tr, 'tani']), 3000,
                valid_sets=[lgb.Dataset(A.loc[dv, FE], A.loc[dv, 'tani'])], callbacks=[lgb.early_stopping(100, verbose=False)])
A['lgb'] = bst.predict(A[FE], num_iteration=bst.best_iteration)
uids = U.uid.values
top = {}
for c in ['mc', 'mcp', 'mcr', 'lgb']:
    t = A.sort_values(c, ascending=False).drop_duplicates('uid').set_index('uid').tani
    top[c] = t.reindex(uids).fillna(0).values
top['oracle'] = A.groupby('uid').tani.max().reindex(uids).fillna(0).values
res = {'n_units_with_parent': int(A.uid.nunique()), 'lgbm_iters': int(bst.best_iteration), 'leak_rows': int((A.mkey == A.tkey).sum())}
for s, msk in [('test', (U.split == 'test').values), ('test_np', ((U.split == 'test') & U.np).values), ('dev', (U.split == 'dev').values)]:
    r = {}
    for c in top:
        r[c] = {'mean_tani': boot(top[c][msk]), 'share_tani>=0.7': round(float((top[c][msk] >= 0.7).mean()), 4)}
        if c != 'mc':
            r[c]['vs_base'] = boot(top[c][msk], top['mc'][msk])
    r['n'] = int(msk.sum())
    res[s] = r
json.dump(res, open(f'{W}/report_analog.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
