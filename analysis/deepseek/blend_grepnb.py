"""Grep notebook cell sources for a regex; print cell index + line no + text."""
import json, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
nb = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
pat = re.compile(sys.argv[2])
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    for j, ln in enumerate(''.join(c.get('source', [])).splitlines()):
        if pat.search(ln):
            print(f'c{i:02d}:{j+1}: {ln.strip()[:240]}')
