import json, pickle
from collections import Counter
from pathlib import Path

W = Path('analysis/deepseek/work')
d = json.load(open(W / 'n1_leakfree_san.json'))
print(json.dumps(d['diagnostics'], indent=1)[:3000])
print([(r['name'], r['fires'], r['fix'], r['hurt'], r['units']) for r in d['results']])

s300 = pickle.load(open(W / 'r5_scores_300.pkl', 'rb'))
print(s300.keys())
rows = s300['rows']
print(len(rows))
print({k: (type(v).__name__, len(v) if hasattr(v, '__len__') else v) for k, v in rows[0].items()})
print(Counter(len(r['keys']) for r in rows).most_common(5))
s1000 = pickle.load(open(W / 'r5_scores_1000.pkl', 'rb'))
print(s1000.keys(), len(s1000['rows']))
print({k: (type(v).__name__, len(v) if hasattr(v, '__len__') else v) for k, v in s1000['rows'][0].items()})
