import json, sys

nb = json.load(open('kaggle/p531r2w/casmi26-p531r2w.ipynb', encoding='utf-8'))
cs = nb['cells']
for i, c in enumerate(cs):
    src = ''.join(c['source'])
    print(i, c['cell_type'], len(src), src[:100].replace('\n', ' '))
