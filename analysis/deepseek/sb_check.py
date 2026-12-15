"""Identity checks before trusting the strong-base numbers."""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
from p514_bench2 import build  # noqa: E402

lam = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
nlc = json.loads((ROOT / 'analysis/deepseek/work/stack/nlc_scores.json').read_text(encoding='utf-8'))
L = {m['mid']: m for m in lam}
b25 = build(25)
print('build(25) molecules', len(b25), 'lamleak', len(lam))
mis = [m['mid'] for m in b25 if m['mid'] not in L]
print('  mids in build not in lamleak:', len(mis))
bad = 0
for m in b25:
    l = L.get(m['mid'])
    if not l:
        continue
    if m['smis'] != l['smis'] or m['truth'] != l['truth'] or m['fms'] != l['fms']:
        bad += 1
print('  molecules whose (smis, fms, truth) differ from lamleak bench:', bad)
print()
print('NLC coverage of build(25) candidates:')
tot = hit = 0
for m in b25:
    rec = nlc.get(m['mid'])
    if not rec or not rec.get('score'):
        continue
    sm = dict(zip(L[m['mid']]['smis'], rec['score']))
    hit += sum(1 for s in m['smis'] if sm.get(s) is not None)
    tot += len(m['smis'])
print(f'  {hit}/{tot} = {hit / tot:.4f}   molecules with NLC {sum(1 for m in b25 if nlc.get(m["mid"]))}/{len(b25)}')
b31 = build(31)
print()
print('build(31): molecules', len(b31), 'median list', sorted(len(m['smis']) for m in b31)[len(b31) // 2],
      'longer than 25:', sum(1 for m in b31 if len(m['smis']) > 25))
