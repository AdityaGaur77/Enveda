import json, sys, os, difflib
sys.stdout.reconfigure(encoding='utf-8')
base = r'C:\Users\adity\Downloads\Enveda'
out = os.path.join(base, 'analysis', 'deepseek', 'r5diff_cells')
def load(p):
    nb = json.load(open(os.path.join(base,p), encoding='utf-8'))
    return [(c['cell_type'], ''.join(c['source'])) for c in nb['cells']]
A = load(r'kaggle\p524\casmi26-p524.ipynb')
B = load(r'kaggle\p531s\casmi26-p531s.ipynb')
C = load(r'kaggle\p531m\casmi26-p531m.ipynb')
def w(name, s):
    open(os.path.join(out,name), 'w', encoding='utf-8').write(s)
    print('wrote', name, len(s))
for nm,(x,y) in {
  'd_c32': (A[32][1], B[32][1]),
  'd_c33': (A[33][1], B[33][1]),
  'd_c32m': (B[32][1], C[45][1]),
  'd_c33m': (B[33][1], C[46][1]),
}.items():
    d=list(difflib.unified_diff(x.splitlines(), y.splitlines(), lineterm='', n=4))
    w(nm+'.txt', '\n'.join(d))
