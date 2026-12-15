import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']
print('n cells:', len(cells))
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    first = src.strip().split('\n')[0][:110] if src.strip() else '(empty)'
    nlines = src.count('\n') + 1
    print(f"{i:3d} [{c['cell_type']:8s}] {nlines:5d} lines | {first}")
