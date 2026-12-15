import json, sys, os, difflib, re
sys.stdout.reconfigure(encoding='utf-8')
base = r'C:\Users\adity\Downloads\Enveda'
out = os.path.join(base, 'analysis', 'deepseek', 'r5diff_cells')
def load(p):
    nb = json.load(open(os.path.join(base,p), encoding='utf-8'))
    return [(c['cell_type'], ''.join(c['source'])) for c in nb['cells']]
A = load(r'kaggle\p524\casmi26-p524.ipynb')
B = load(r'kaggle\p531s\casmi26-p531s.ipynb')
def trunc(lines):
    return [l if len(l)<300 else l[:120]+' ...[TRUNC %d chars]... '%len(l)+l[-60:] for l in lines]
for nm,(x,y) in {'d_c32_trunc':(A[32][1],B[32][1])}.items():
    d=list(difflib.unified_diff(trunc(x.splitlines()), trunc(y.splitlines()), lineterm='', n=4))
    open(os.path.join(out,nm+'.txt'),'w',encoding='utf-8').write('\n'.join(d))
    print(nm, len(d))
