import json, os, glob, difflib, re

K = r'C:\Users\adity\Downloads\Enveda\kaggle'

def cells(p):
    nb = json.load(open(p, encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']

base = cells(os.path.join(K, 'p531s', 'casmi26-p531s.ipynb'))
btxt = '\n'.join(base)
blines = [l for l in btxt.splitlines() if l.strip()]

for d in sorted(os.listdir(K)):
    if not d.startswith('p531') or d == 'p531s':
        continue
    g = glob.glob(os.path.join(K, d, '*.ipynb'))
    if not g:
        continue
    try:
        c = cells(g[0])
    except Exception as e:
        print('==', d, 'ERR', e)
        continue
    t = '\n'.join(c)
    tl = [l for l in t.splitlines() if l.strip()]
    added = [l.strip() for l in difflib.unified_diff(blines, tl, n=0, lineterm='') if l.startswith('+') and not l.startswith('+++')]
    removed = [l.strip() for l in difflib.unified_diff(blines, tl, n=0, lineterm='') if l.startswith('-') and not l.startswith('---')]
    print('==', d, 'cells', len(c), 'added', len(added), 'removed', len(removed))
    # only show lines that look like config/constants
    def interesting(ls):
        out = []
        for l in ls:
            s = l[1:].strip()
            if not s or s.startswith('#'):
                continue
            if re.match(r'^[A-Z_0-9]{3,}\s*[=:]', s) or re.search(r'(cap|CAP|LAM|lam|GAMMA|gamma|TIER|tier|MAX|MIN|_MAX|_MIN|ENABLE|WEIGHT|weight|SLOT|slot|POOL|pool|GUARD|guard|TOP|top|N_|n_)\s*=', s):
                out.append(s[:170])
        return out
    ai = interesting(added)
    ri = interesting(removed)
    for l in ai[:25]:
        print('   +', l)
    for l in ri[:25]:
        print('   -', l)
    print()
