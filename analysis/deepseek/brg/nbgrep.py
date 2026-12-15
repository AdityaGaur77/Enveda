import json, re, sys

nb = json.load(open('kaggle/p531r2b/casmi26-p531r2b.ipynb', encoding='utf-8'))
cells = nb['cells']

pat = sys.argv[1] if len(sys.argv) > 1 else 'notrestpos'
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    for m in re.finditer(pat, src):
        s = max(0, m.start()-300); e = min(len(src), m.end()+300)
        ln = src[:m.start()].count('\n') + 1
        print(f"=== cell {i} line {ln}")
        print(src[s:e])
        print()
