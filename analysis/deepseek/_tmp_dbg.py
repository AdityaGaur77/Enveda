import json, pandas as pd, numpy as np
from pathlib import Path
R=Path(r'C:/Users/adity/Downloads/Enveda')
WORK=R/'analysis/deepseek/work'
scores=pd.read_pickle(WORK/'r8_tims_scores_300.pkl')
rows=scores['rows']
q=pd.read_parquet(WORK/'r8_tims_queries.parquet')
byq={r['qk']:r for r in rows}
# check
for qr in q.itertuples(index=False):
    qk=str(qr.key)
    r=byq.get(qk)
    if not r: continue
    keys=list(r['keys'])
    print(qk, 'nkeys', len(keys), 'truth_in', qk in set(keys))
    break
# count
nin=sum(1 for r in rows if r['qk'] in set(r['keys']))
print('truth in scored', nin, 'of', len(rows))
# but analysis said 104 present? look at the analysis json
a=json.load(open(WORK/'r8_tims_analysis.json'))
print('arm cp n_present', a['arms']['cp']['n_present'])
print('meta', a['meta'])
# check a per_query
pq=a['per_query'][0]
print(pq)
