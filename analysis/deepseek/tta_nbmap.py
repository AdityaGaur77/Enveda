import json, sys
p = r'C:/Users/adity/Downloads/Enveda/kaggle/p514-kz/casmi26-p514-kz.ipynb'
nb = json.load(open(p, encoding='utf-8'))
print('cells', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
    first = src.strip().splitlines()[0][:110] if src.strip() else ''
    print(i, c['cell_type'], len(src), '|', first)
