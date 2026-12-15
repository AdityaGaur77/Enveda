import json
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr

R = 'work'
nrk = json.load(open(f'{R}/newranker/newranker_npfree.json'))
B = [lgb.Booster(model_str=s) for s in nrk['boosters']]
fk = [f'f_{c}' for c in nrk['features']]

rk = pd.read_parquet(f'{R}/out_v69-fair0/rank_rows.parquet')
e1 = pd.read_parquet(f'{R}/out_v69-fair0/eng1_rows.parquet')
for mid in ['m_s08636', 'm_s05ae7', 'm_s09231']:
    g = e1[e1.mid == mid].copy()
    X = g[fk].values.astype(np.float32)
    g['new'] = np.mean([b.predict(X, num_threads=4) for b in B], axis=0)
    # merge v_rank
    rr = rk[rk.mid == mid][['key', 'v_rank', 'final_rank']]
    g = g.merge(rr, on='key', how='left')
    sub = g[g.v_rank.notna() & (g.v_rank < 99)]
    print(mid, 'n', len(sub))
    print('  spearman(new, v_rank)', round(spearmanr(sub['new'], sub.v_rank).correlation, 3),
          '| spearman(old_score, v_rank)', round(spearmanr(sub.old_score, sub.v_rank).correlation, 3),
          '| spearman(new, old_score)', round(spearmanr(sub['new'], sub.old_score).correlation, 3))
    print('  rank1 by new:', sub.sort_values('new', ascending=False).key.iloc[0],
          '| rank1 by v_rank:', sub.sort_values('v_rank').key.iloc[0])
