import difflib, json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def code_cells(p):
    nb = json.loads(Path(p).read_text(encoding='utf-8'))
    return [''.join(c.get('source', [])) for c in nb['cells'] if c['cell_type'] == 'code']


kz = code_cells('kaggle/p514-kz/casmi26-p514-kz.ipynb')
p487 = code_cells('kaggle/p487/casmi26-p487.ipynb')
nn = code_cells('kaggle/nn480/casmi26-nn480.ipynb')

for tag, a, b in (('kz04 vs p487_04 (frozen)', kz[4], p487[4]),
                  ('kz15 vs p487_14 (APEX)', kz[15], p487[14])):
    print('=' * 30, tag)
    d = list(difflib.unified_diff(a.splitlines(), b.splitlines(), 'kz', 'p487', n=1))
    print(f'  diff lines {len(d)}')
    for l in d[:60]:
        print('   ' + l[:200])

print('=' * 30, 'nn11 head (neural cell)')
for i, l in enumerate(nn[11].splitlines()[:70]):
    print(f'{i+1}: {l[:200]}')
