"""Print exact reprs of the patch anchors so the doc quotes them verbatim."""
import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
nb = json.loads((ROOT / 'kaggle/p514-kz/casmi26-p514-kz.ipynb').read_text(encoding='utf-8'))
src = ''.join(nb['cells'][29]['source'])
lines = src.split('\n')
for i, s in enumerate(lines, 1):
    if '_base_scores' in s or 'top_n=25, min_covered=2' in s or '_reordered' in s or '_order = _gl_fuse' in s:
        print(f'{i:4d} {s!r}')
