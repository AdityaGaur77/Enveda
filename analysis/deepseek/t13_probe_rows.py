import pandas as pd
d = pd.read_pickle(r'analysis/deepseek/work/r5_scores_300.pkl')
r = d['rows'][0]
print(list(r.keys()))
print({k: (type(v).__name__, len(v) if hasattr(v, '__len__') else v) for k, v in r.items()})
print(d.get('meta'))
