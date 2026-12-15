import json, os, glob, difflib

K = r'C:\Users\adity\Downloads\Enveda\kaggle'

def cells(p):
    nb = json.load(open(p, encoding='utf-8'))
    out = []
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            out.append(''.join(c['source']))
    return out

base = cells(os.path.join(K, 'p531s', 'casmi26-p531s.ipynb'))
print('p531s cells', len(base), 'chars', sum(map(len, base)))

names = sorted(d for d in os.listdir(K) if d.startswith('p531'))
for n in names:
    g = glob.glob(os.path.join(K, n, '*.ipynb'))
    if not g:
        continue
    try:
        c = cells(g[0])
    except Exception as e:
        print(n, 'ERR', e)
        continue
    print('%-12s cells=%d chars=%d' % (n, len(c), sum(map(len, c))))
