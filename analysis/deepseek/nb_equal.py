"""Are the CPU and GPU notebooks identical apart from the cell-0 stand-in?"""
import hashlib
import json
from pathlib import Path

def cells(p):
    nb = json.loads(Path(p).read_text(encoding='utf-8'))
    return [''.join(c.get('source', [])) for c in nb['cells']]

g = cells('kaggle/p514-vt2/casmi26-p514-vt2.ipynb')
c = cells('kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb')
print(f'gpu={len(g)} cpu={len(c)}')

import difflib
same = 0
for i in range(min(len(g), len(c) - 1)):
    a, b = g[i], c[i + 1]
    if a == b:
        same += 1
        continue
    print(f'\n[cell gpu {i} vs cpu {i+1}] differs  gpu={len(a)} cpu={len(b)}')
    for line in difflib.unified_diff(a.splitlines(), b.splitlines(), 'gpu', 'cpu', n=1, lineterm=''):
        if line.startswith(('+', '-')) and not line.startswith(('+++', '---')):
            print('   ', line[:220])
print(f'\nidentical: {same}/{min(len(g), len(c)-1)}')
print('cpu cell0 hash', hashlib.sha256(c[0].encode()).hexdigest()[:16])
