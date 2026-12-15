import pickle, json
from pathlib import Path
W = Path(__file__).resolve().parents[2]/'analysis/deepseek/work'
d=pickle.load(open(W/'r8_tims_scores_300.pkl','rb'))
r=d['rows'][0]
print('row keys', list(r))
for k,v in r.items():
    print(k, type(v).__name__, len(v) if hasattr(v,'__len__') else v, str(v)[:200])
print('meta', str(d['meta'])[:600])
