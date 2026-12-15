import pickle, json
from pathlib import Path
import pandas as pd

W = Path('analysis/deepseek/work')
d = pd.read_pickle(W/'r5_scores_300.pkl')
print('meta300', d['meta'])

for name in ['r5_scores_300_extra.pkl', 'r5_scores_1000.pkl', 'r5_t_1000c.pkl', 'r5_pool_cands2_all.parquet']:
    p = W/name
    if not p.exists():
        print(name, 'MISSING'); continue
    if p.suffix == '.parquet':
        x = pd.read_parquet(p)
        print(name, x.shape, list(x.columns))
        if 'qk' in x: print(' qk n', x.qk.astype(str).nunique())
    else:
        x = pd.read_pickle(p)
        print(name, type(x), x.keys() if isinstance(x, dict) else '', (len(x['rows']) if isinstance(x, dict) and 'rows' in x else ''))
        if isinstance(x, dict) and 'rows' in x and x['rows']:
            print(' row keys', list(x['rows'][0].keys()))
            if isinstance(x.get('meta'), dict): print(' meta', x['meta'])

j = json.loads((W/'r5_analysis_300.json').read_text())
print('analysis300 type', type(j), list(j.keys())[:10] if isinstance(j, dict) else len(j))
