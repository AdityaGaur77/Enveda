"""What's in work/isobench/bench.json, and is torch/ml deps available?"""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
b = json.loads((ROOT / 'work/isobench/bench.json').read_text(encoding='utf-8'))
print('type', type(b).__name__, 'len', len(b))
m = b[0] if isinstance(b, list) else next(iter(b.values()))
print('keys', list(m.keys()))
for k, v in m.items():
    print(f'  {k}: {type(v).__name__} {str(v)[:160]}')
for mod in ('numpy', 'pandas', 'torch', 'lightgbm', 'rdkit', 'pyarrow'):
    try:
        __import__(mod)
        print('have', mod)
    except Exception as e:
        print('MISSING', mod, type(e).__name__)
print(sys.version)
