import json, sys, hashlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def cells(p):
    nb = json.loads(Path(p).read_text(encoding='utf-8'))
    return [''.join(c.get('source', [])) for c in nb['cells'] if c['cell_type'] == 'code']


a = cells(sys.argv[1])
b = cells(sys.argv[2])
ha = [hashlib.sha256(s.encode()).hexdigest()[:12] for s in a]
hb = [hashlib.sha256(s.encode()).hexdigest()[:12] for s in b]
print('A cells', len(a), 'B cells', len(b))
shared = set(ha) & set(hb)
print('shared cells', len(shared))
for i, h in enumerate(ha):
    tag = 'SHARED' if h in shared else 'only-A'
    print(f'  A{i:02d} {h} {len(a[i]):7d} {tag}')
for j, h in enumerate(hb):
    if h not in shared:
        print(f'  B{j:02d} {h} {len(b[j]):7d} only-B')
