"""For a notebook: print cell index + line number for every match of a pattern."""
import io
import json
import re
import sys

p, pat = sys.argv[1], sys.argv[2]
nb = json.load(io.open(p, encoding='utf-8', errors='replace'))
rx = re.compile(pat)
for ci, cell in enumerate(nb['cells']):
    src = ''.join(cell.get('source', []))
    for li, ln in enumerate(src.split('\n'), 1):
        if rx.search(ln):
            print(f'cell {ci:>2} line {li:>4}  {ln.strip()[:180]}')
