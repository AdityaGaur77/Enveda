import json, sys, os
p = r'C:/Users/adity/Downloads/Enveda/kaggle/p514-kz/casmi26-p514-kz.ipynb'
print('bytes', os.path.getsize(p))
nb = json.load(open(p, encoding='utf-8'))
src = ''.join(nb['cells'][17]['source'])
lines = src.splitlines()
print('cell17 lines', len(lines))
for i, l in enumerate(lines[:120]):
    print(f'{i:4d} {l}')
