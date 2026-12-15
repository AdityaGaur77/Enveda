import json, sys
nb = json.load(open(r'kaggle/p531r2b/casmi26-p531r2b.ipynb', encoding='utf-8'))
cells = [c for c in nb['cells'] if c['cell_type']=='code']
print('n code cells', len(cells))
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    first = src.strip().splitlines()[0] if src.strip() else ''
    print(i, len(src), first[:120])
if len(sys.argv) > 1:
    idx = int(sys.argv[1])
    print('='*100)
    print(''.join(cells[idx]['source']))
