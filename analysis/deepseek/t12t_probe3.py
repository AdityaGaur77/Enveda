import json
from pathlib import Path
W = Path('analysis/deepseek/work')
d = json.load(open(W / 'brsig_ice_in_r5.json'))
print('n rows', len(d))
print('row keys', list(d[0].keys()))
x = d[0]
for k, v in x.items():
    print(k, type(v).__name__, (len(v) if hasattr(v, '__len__') else v))
print(json.dumps({k: (v[:3] if isinstance(v, list) else v) for k, v in x.items() if k != 'cands'}, indent=1))
