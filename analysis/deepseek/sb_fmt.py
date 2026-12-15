import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
nlc = json.loads((ROOT / 'analysis/deepseek/work/stack/nlc_scores.json').read_text(encoding='utf-8'))
print('records', len(nlc))
k = next(iter(nlc))
print('keys', nlc[k].keys())
print('sample', {kk: (str(vv)[:120]) for kk, vv in nlc[k].items()})
have = sum(1 for v in nlc.values() if v.get('score'))
print('with non-empty score', have)
import collections
print(collections.Counter(tuple(sorted(v.keys())) for v in nlc.values()).most_common(6))
print()
nn = json.loads((ROOT / 'analysis/deepseek/work/strongbase/neural.json').read_text(encoding='utf-8'))
print('neural mids', len(nn), 'mean cands', sum(len(v) for v in nn.values()) / len(nn))
k = next(iter(nn))
s = next(iter(nn[k]))
print('neural sample', k, s, nn[k][s])
