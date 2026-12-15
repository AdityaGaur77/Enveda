import json, os, re
ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'p514-vt2-cpu', 'casmi26-p514-vt2.ipynb')
nb = json.load(open(NB, encoding='utf-8'))
src = nb['cells'][28]['source']
if isinstance(src, list):
    src = ''.join(src)
for pat in ('[vt2]', '_vt_overlay', 'except', 'NB_T0', 'BUDGET', 'VT_CFG =', 'cpu_count'):
    print('\n=== occurrences of', pat, '===')
    for m in re.finditer(re.escape(pat), src):
        a = max(0, m.start() - 220); b = min(len(src), m.start() + 320)
        print('--- at', m.start())
        print(src[a:b])
