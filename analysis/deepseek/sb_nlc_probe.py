"""Structure of the cached NLC scores and the NLC cell's entry points."""
import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
s = json.loads((ROOT / 'analysis/deepseek/work/stack/nlc_scores.json').read_text(encoding='utf-8'))
k = next(iter(s))
print('n mids', len(s), 'sample key', k, 'fields', list(s[k].keys()))
print({f: (v if not isinstance(v, list) else f'list[{len(v)}] {v[:3]}') for f, v in s[k].items()})
b = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
m = next(x for x in b if x['mid'] == k)
print('bench smis', len(m['smis']), 'nlc score len', len(s[k]['score'] or []))
cell = (ROOT / 'analysis/deepseek/nlc_patch_new.txt').read_text(encoding='utf-8')
i = cell.index('def _nlc_apply')
print(cell[i - 1200:i + 400])
