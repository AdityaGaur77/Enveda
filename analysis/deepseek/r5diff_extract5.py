import json, sys, os, re, base64, lzma, hashlib
sys.stdout.reconfigure(encoding='utf-8')
base = r'C:\Users\adity\Downloads\Enveda'
out = os.path.join(base, 'analysis', 'deepseek', 'r5diff_cells')
def load(p):
    nb = json.load(open(os.path.join(base,p), encoding='utf-8'))
    return [(c['cell_type'], ''.join(c['source'])) for c in nb['cells']]
A = load(r'kaggle\p524\casmi26-p524.ipynb')
B = load(r'kaggle\p531s\casmi26-p531s.ipynb')
for tag, nb, idx in (('p524',A,32), ('p531s',B,32)):
    s = nb[idx][1]
    print('==',tag, len(s))
    # find quoted strings >=100 chars
    for m in re.finditer(r"'([^']{100,})'", s):
        q=m.group(1)
        if q.startswith('anal') or q.startswith('analog_core') or len(q)>1000:
            print('  cand len',len(q), q[:40])
