"""Cell-by-cell head of both notebooks (to cite indices correctly)."""
import json
from pathlib import Path

for p in ('kaggle/p514-vt2/casmi26-p514-vt2.ipynb', 'kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb'):
    nb = json.loads(Path(p).read_text(encoding='utf-8'))
    cells = [''.join(c.get('source', [])) for c in nb['cells']]
    print(f'\n===== {p}: {len(cells)} cells')
    for i, s in enumerate(cells):
        head = s.strip().splitlines()[0][:90] if s.strip() else '(empty)'
        print(f'  [{i:2d}] {len(s):6d}  {head}')
