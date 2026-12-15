import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def code_cells(p):
    nb = json.loads(Path(p).read_text(encoding='utf-8'))
    return [''.join(c.get('source', [])) for c in nb['cells'] if c['cell_type'] == 'code']


kz = code_cells('kaggle/p514-kz/casmi26-p514-kz.ipynb')
p487 = code_cells('kaggle/p487/casmi26-p487.ipynb')
nn = code_cells('kaggle/nn480/casmi26-nn480.ipynb')

print('--- kz cell lengths')
for i, s in enumerate(kz):
    print(f'  kz{i:02d} {len(s):7d} | {s.strip().splitlines()[0][:90] if s.strip() else ""}')
print('--- p487 cell lengths')
for i, s in enumerate(p487):
    print(f'  p487_{i:02d} {len(s):7d} | {s.strip().splitlines()[0][:90] if s.strip() else ""}')
print('--- nn480 cell lengths')
for i, s in enumerate(nn):
    print(f'  nn{i:02d} {len(s):7d} | {s.strip().splitlines()[0][:90] if s.strip() else ""}')

for name, cells in (('kz', kz), ('p487', p487), ('nn480', nn)):
    blob = '\n'.join(cells)
    print(f'--- {name}: 44436b2d {"YES" if "44436b2d" in blob else "no"}; '
          f'0.125 {"YES" if "0.125" in blob else "no"}; 0.375 {"YES" if "0.375" in blob else "no"}; '
          f'romanrozen {"YES" if "romanrozen" in blob else "no"}; RR8 {"YES" if "RR8" in blob else "no"}')
