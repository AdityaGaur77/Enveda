import json, pandas as pd, numpy as np
d = json.load(open('work/newranker/newranker_npfree.json'))
import lightgbm as lgb
gains = []
for s in d['boosters']:
    b = lgb.Booster(model_str=s)
    gains.append(b.feature_importance('gain'))
G = np.mean(gains, axis=0)
feats = d['features']
zg = [f for f, g in zip(feats, G) if g == 0]
print('zero in all boosters:', len(zg))
for f in zg: print(' ', f)
# variance of f cols in eng1
e = pd.read_parquet('work/out_v69-fair0/eng1_rows.parquet')
fcols = [c for c in e.columns if c.startswith('f_')]
nun = e[fcols].nunique(dropna=False)
const = sorted(nun[nun <= 1].index.tolist())
print('constant cols in fair0:', len(const), const[:20])
# old ranker features
man = json.load(open('work/v4_models/manifest.json')) if False else None
