import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'analysis' / 'isobench'))
import eval_bench as E

mols = json.loads((ROOT / 'work' / 'isobench' / 'bench.json').read_text(encoding='utf-8'))
S = E.load_scores()
for name in ('glacier', 'metfrag', 'glacier_stock', 'glacier_ft2'):
    tot = cov = full = 0
    for m in mols:
        d = S.get(name, {}).get(m['mid']) or {}
        n = len(m['cands'])
        c = sum(1 for x in m['cands'] if d.get(x['smiles']) is not None)
        tot += n; cov += c; full += int(c == n)
    print(f'{name:14s} coverage {cov/tot:.3f}  molecules fully covered {full}/{len(mols)}')
print('scorers', sorted(S))
