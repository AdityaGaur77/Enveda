"""Print full source of the cells of a notebook whose text matches a regex, with cell indices."""
import io
import json
import re
import sys

p = sys.argv[1]
pat = re.compile(sys.argv[2], re.I)
nb = json.load(io.open(p, encoding='utf-8', errors='replace'))
print('NOTEBOOK', p, 'cells', len(nb.get('cells', [])))
for ci, cell in enumerate(nb.get('cells', [])):
    src = cell.get('source', [])
    if isinstance(src, str):
        src = [src]
    t = ''.join(src)
    if pat.search(t):
        print('=' * 100)
        print(f'CELL {ci} ({cell.get("cell_type")})')
        for li, ln in enumerate(t.split('\n'), 1):
            print(f'{li:>4}: {ln}')
