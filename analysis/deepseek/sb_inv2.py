"""Can we score the bench with the sanpier model? Inspect isobench bench.json + torch availability."""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
b = json.loads((ROOT / 'work/isobench/bench.json').read_text(encoding='utf-8'))
print('molecules', len(b))
print('keys', sorted(b[0].keys()))
print('spectrum keys', sorted(b[0]['spectra'][0].keys()) if b[0].get('spectra') else None)
print('n spectra', [len(m['spectra']) for m in b[:5]])
print('n cands', [len(m['cands']) for m in b[:5]])
print('cand keys', sorted(b[0]['cands'][0].keys()))
print('mid sample', b[0]['mid'], 'lib', b[0].get('lib'))
try:
    import torch
    print('torch', torch.__version__)
except Exception as e:
    print('no torch:', e)
for m in ('numpy', 'rdkit', 'pandas', 'lightgbm'):
    try:
        mod = __import__(m)
        print(m, getattr(mod, '__version__', 'ok'))
    except Exception as e:
        print('no', m, e)
