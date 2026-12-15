import json, re, sys

nb = json.load(open('kaggle/p531r2b/casmi26-p531r2b.ipynb', encoding='utf-8'))
cells = nb['cells']
print('n cells', len(cells))
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    print(f"--- cell {i} ({c['cell_type']}) {len(src)} chars  head: {src[:120]!r}")
