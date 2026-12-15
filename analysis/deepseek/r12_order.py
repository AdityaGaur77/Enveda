"""Locate, in the p531s notebook, (a) the pxm_merge/final-layer cell index and
(b) the e160 fusion cell index, and print every code cell between them that
writes submission.csv.  This fixes the true pipeline order and therefore which
row length the fusion cell sees.
"""
import json
import re

NB = r'kaggle/p531s/casmi26-p531s.ipynb'
nb = json.loads(open(NB, encoding='utf-8', errors='replace').read())
cells = nb['cells']

MARKS = [
    ('pxm_merge/final-layer', lambda s: '_pxm_main' in s or 'pxm_merge(' in s),
    ('e160-fusion', lambda s: '_run_e143' in s),
    ('STRAT', lambda s: 'STRAT_ON' in s),
    ('C2-swap', lambda s: '_c2_run' in s),
    ('K14-dedup/final-assert', lambda s: 'between(1, 25)' in s and 'reclaimed' in s),
    ('V8-mass-prior', lambda s: 'MASS_PEN' in s and 'mass_pen_map' in s),
]

print('=== marked cells in the p531s notebook ===')
for i, c in enumerate(cells):
    if c.get('cell_type') != 'code':
        continue
    s = ''.join(c['source'])
    for name, fn in MARKS:
        if fn(s):
            print(f'  nb cell {i:3d}  {name}')

print()
print('=== every code cell that writes submission.csv (in order) ===')
for i, c in enumerate(cells):
    if c.get('cell_type') != 'code':
        continue
    s = ''.join(c['source'])
    writes = ('submission.csv' in s and ('to_csv' in s or 'os.replace' in s or 'write_text' in s
                                         or 'open(' in s and 'w' in s))
    if writes:
        lines = [ln.strip() for ln in s.splitlines()
                 if ('submission.csv' in ln and ('to_csv' in ln or 'replace' in ln or "open(" in ln))
                 or re.search(r'\[:\s*25\s*\]', ln) or 'between(1, 25)' in ln or 'between(1,25)' in ln]
        head = next((ln.strip() for ln in s.splitlines() if ln.strip() and not ln.strip().startswith('#')), '')
        print(f'  nb cell {i:3d}  {head[:70]}')
        for ln in lines[:5]:
            print(f'        {ln[:110]}')
