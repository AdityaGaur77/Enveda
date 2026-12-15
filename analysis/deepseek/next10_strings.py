"""Occurrence check for the exact old strings used by next10.md, against the kz notebook."""
import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
nb = json.loads((ROOT / 'kaggle/p514-kz/casmi26-p514-kz.ipynb').read_text(encoding='utf-8'))
cells = [(''.join(c['source']), i) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']

BASE = '                _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]'
LAM = '''                                               [0.5, 0.5], top_n=25, min_covered=2)'''
TOPN = 'top_n=25, min_covered=2)'
REORDER = '                _reordered = [_top25[i] for i in _order]'

for name, s in (('BASE', BASE), ('LAM', LAM), ('TOPN', TOPN), ('REORDER', REORDER)):
    hits = [(i, src.count(s)) for src, i in cells if src.count(s)]
    print(f'{name:8s} total={sum(c for _, c in hits)}  cells={hits}')
