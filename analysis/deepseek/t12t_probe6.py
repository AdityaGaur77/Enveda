import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import n1_leakfree as N

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'analysis/deepseek/work'
clean_df = pd.read_parquet(W / 'r5_clean150.parquet')
clean = set(clean_df.key.astype(str))
D6 = pickle.load(open(W / 't12t_six.pkl', 'rb'))
rows = {str(r['qk']): r for r in pd.read_pickle(W / 'r5_scores_300.pkl')['rows'] if str(r['qk']) in clean}
rows.update({str(r['qk']): r for r in pd.read_pickle(W / 'r5_scores_1000.pkl')['rows'] if str(r['qk']) in clean})
lens, ovs, tov = [], [], []
for d in D6:
    qk = d['qk']
    r = rows[qk]
    from collections import Counter
    lens.append(len(d['S']))
    allkeys = set(str(k) for k in r['keys'])
    ovs.append(len(set(d['keys']) & allkeys) / len(set(d['keys'])))
    tov.append(d['truth'] in allkeys)
print('cand len', sorted(Counter(lens).items())[:12], 'mean', np.mean(lens))
print('key overlap', np.mean(ovs))
print('truth in full pool rows', sum(tov), '/', len(D6))
# truth in cands vs full pool
tt = sum(1 for d in D6 if d['truth'] in set(d['keys']))
print('truth in six cands', tt)
