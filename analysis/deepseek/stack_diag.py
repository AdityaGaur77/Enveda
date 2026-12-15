import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
sc = json.loads((ROOT / 'analysis/deepseek/work/stack/nlc_scores.json').read_text(encoding='utf-8'))
nt = [m for m in mols if not m['truth_in_msg_train']]
print('not-train', len(nt), 'scored keys', len(sc))
missing = [m['mid'] for m in nt if m['mid'] not in sc]
print('missing', len(missing), missing[:10])
dups = {}
for m in nt:
    dups[m['mid']] = dups.get(m['mid'], 0) + 1
print('duplicate mids', {k: v for k, v in dups.items() if v > 1})
print('key sample', list(sc)[:3])
