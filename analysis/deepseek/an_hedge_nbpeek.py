import json, sys

nb = json.load(open('analysis/deepseek/casmi26-p514-kz.analog.ipynb', encoding='utf-8'))
cells = nb['cells']
print('ncells', len(cells))
for i, c in enumerate(cells):
    src = c.get('source') if isinstance(c.get('source'), str) else ''.join(c.get('source', []))
    head = src[:90].replace('\n', ' / ')
    print(i, c['cell_type'], len(src), head)
print('---- last cell ----')
src = cells[-1]['source']
if not isinstance(src, str):
    src = ''.join(src)
print(src)
